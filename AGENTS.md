<!-- SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC -->
<!-- SPDX-License-Identifier: MIT -->
# AGENTS.md - Development Guide for AI Coding Agents

## Repository Overview

This is a multi-language implementation of the OME Next Generation File Format
(NGFF) Zarr specification with three main packages:

- **`py/`** - Core Python implementation with CLI and library (ngff-zarr)
- **`mcp/`** - Model Context Protocol server for AI integration (ngff-zarr-mcp)
- **`ts/`** - TypeScript implementation for Node and browser environments
  (@fideus-labs/ngff-zarr)

The human-facing contributor guide lives in `docs/development.md`, rendered at
<https://ngff-zarr.readthedocs.io/en/latest/development.html>; `CONTRIBUTING.md`
is a short pointer to it. When workflow, commit, or tooling conventions change,
update `docs/development.md` alongside this file so the two stay in sync.

## Core Architecture Patterns

### Data Flow: The Multiscale Pipeline

The central workflow follows this pattern across all implementations:

1. **Input → NgffImage**: Convert various formats to `NgffImage` (single scale +
   metadata)
2. **NgffImage → NgffMultiscales**: Generate multiple resolution levels via
   `to_multiscales()`
3. **NgffMultiscales → OME-Zarr**: Write to zarr stores via `to_ome_zarr()`
4. **OME-Zarr → NgffMultiscales**: Read back via `from_ome_zarr()`

### Key Data Classes

- **`NgffImage`**: Single-scale image with dims, scale, translation, and
  dask/lazy array data
- **`NgffMultiscales`**: Container for multiple `NgffImage` scales + OME-Zarr
  metadata
- **`Metadata`**: OME-Zarr spec metadata (axes, datasets, coordinate
  transformations)

## Build & Test Commands

**All development uses pixi for consistent environments:**

### Python (py/)

```bash
pixi run --as-is test                    # Run pytest test suite
pixi run --as-is pytest path/to/test.py::test_name  # Single test
pixi run --as-is lint                    # Run prek hooks (ruff, etc.)
pixi run --as-is format                  # Format code
```

> **Note:** The `lint` task runs all prek hooks including `ruff format`.
> Always run `lint` before committing to catch both linting and formatting issues.

Pyodide (Node >= 25; the Node harness installs the wheel with micropip and
runs `py/test/pyodide/test_pyodide.py` against the `@fideus-labs/ngff-zarr`
npm package registered as `ngff_zarr_js`; no pixi environment has Node):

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

### MCP Server (mcp/)

```bash
cd mcp && pixi run --as-is test         # Run MCP tests
cd mcp && pixi run --as-is typecheck    # mypy type checking
cd mcp && pixi run --as-is format       # Format code
cd mcp && pixi run --as-is dev          # Run MCP server in dev mode
```

### TypeScript (ts/)

```bash
cd ts && pixi run --as-is install       # npm ci (once, and after lockfile changes)
cd ts && pixi run --as-is test          # Vitest suite (vp test)
cd ts && pixi run --as-is lint          # Oxlint (vp lint)
cd ts && pixi run --as-is fmt           # Oxfmt (vp fmt)
cd ts && pixi run --as-is check         # Format + lint + type check (vp check)
cd ts && pixi run --as-is build         # Emit dist/ (vp pack)
cd ts && pixi run --as-is test-node     # Node tests against the built package
cd ts && pixi run --as-is test-browser  # Playwright browser tests
```

The pixi tasks are thin aliases over the npm scripts in `ts/package.json`,
which run [Vite+](https://viteplus.dev) (`vp`): Vitest, Oxlint, Oxfmt and
tsdown behind one dev dependency. `npm run <script>` from `ts/` works just as
well once `npm ci` has run.

The browser tests that read from the Hugging Face Hub
(`ts/test/browser-npm/hf-network.test.js`) are opt-in:
`NGFF_ZARR_NETWORK_TESTS=1 pixi run --as-is test-browser`. With `HF_TOKEN` set
as well, one more reads with the token: `NGFF_ZARR_HF_PRIVATE_STORE`, the
`hf://` URI of a private store the token may read, or else a public store. Run
them after a change to `ts/src/io/hf_store.ts`; its unit tests
(`ts/test/hf_store_test.ts`, `ts/test/hf_read_test.ts`) use the stand-in Hub of
`ts/test/_hf_hub.ts` and need no network, as does
`ts/test/browser-npm/hf-token.test.js`, which checks in every browser that the
token is not sent on to the CDN.

### Documentation (docs/)

```bash
(cd py && pixi run --as-is -e docs build-docs)  # Sphinx HTML in docs/_build/html
(cd py && pixi run --as-is -e docs build-docs O="-D nb_execution_mode=off")
(cd ts && pixi run node ../scripts/docs/check_tutorial.mjs)
(cd ts && pixi run node ../scripts/docs/check_tutorial.mjs --lesson reading)
```

`build-docs` runs the lessons of the tutorial (`docs/tutorial/*.md`, MyST-NB
notebooks) on CPython and fails when one raises. Four of them read from public
S3 buckets, so it needs the network; `-D nb_execution_mode=off` builds without
running them. Results are cached in `docs/_build/.jupyter_cache`, under a
digest of `py/ngff_zarr`: a lesson runs again when its code changes, and every
lesson runs again after a change to the package. Read the Docs builds clean,
so an S3 error fails its build as well, by design: rebuild the version. The
build also makes a JupyterLite site (`docs/_build/html/lite`) that serves the
wheel of the checkout.

`check_tutorial.mjs` opens every lesson of the built site in headless Chromium
and runs it on Pyodide, with Playwright from `ts/node_modules` and Node from
the `ts/` pixi environment. Once, first: `cd ts && pixi run --as-is install`,
then `pixi run npx playwright install chromium`. Run both after changing a
lesson, and after a change to `py/ngff_zarr` that a lesson could notice.

Lessons follow the conventions in `docs/development.md` ("Write a lesson"):
one code base for CPython and Pyodide, a `piplite` install cell tagged
`remove-cell`, MyST-only syntax in cells tagged `jupyterlite_sphinx_strip`,
writes to `Path(scratch.name)` of a `scratch = tempfile.TemporaryDirectory()`
(not `mkdtemp()`, whose directories outlive every build),
`import ngff_zarr as nz` with `nz.` calls in the code and the text, matplotlib
for figures, results asserted as well as printed, exercises with collapsed
solutions. The `ruff-format` hook skips `{code-cell}` blocks: format their
code by hand to the same style.

## Commit Message Format & Version Management

This repository follows [Conventional Commits](https://www.conventionalcommits.org/)
specification. All commit messages are validated by Commitizen hooks (run via
prek).

### Commit Message Format

```
<type>(<scope>): <subject>

[optional body]

[optional footer]
```

**Types:**
- `feat`: New feature
- `fix`: Bug fix
- `docs`: Documentation changes
- `style`: Code style changes (formatting, etc.)
- `refactor`: Code refactoring
- `perf`: Performance improvements
- `test`: Test changes
- `build`: Build system changes
- `ci`: CI/CD changes
- `chore`: Other changes (dependencies, etc.)

**Scopes (optional but recommended):**
- `py`: Python package (ngff-zarr)
- `mcp`: MCP server package (ngff-zarr-mcp)
- `ts`: TypeScript package (@fideus-labs/ngff-zarr)

**Examples:**
```bash
feat(py): add support for RFC-9 OME-Zarr format
fix(ts): resolve memory leak in multiscale generation
docs: update installation instructions
chore(mcp): update dependencies
```

### Interactive Commit CLI

For help writing compliant commit messages:

```bash
cd py && pixi run commit
cd ts && pixi run commit
cd mcp && pixi run commit
```

### Version Management

Each package is versioned independently using Commitizen:

```bash
# Check current version
cd py && pixi run version-check
cd ts && pixi run version-check
cd mcp && pixi run version-check

# Bump version (analyzes commits, updates changelog, creates tag)
cd py && pixi run bump   # Python package
cd ts && pixi run bump   # TypeScript package
cd mcp && pixi run bump  # MCP package
```

The `bump` task will:
- Analyze commits since last tag
- Determine appropriate version bump (major/minor/patch)
- Update version files automatically
- Generate/update CHANGELOG.md (filtered by package scope)
- Create a git tag (py-v*, mcp-v*, or ts-v*)

### Changelog Filtering

Each package has its own changelog that only includes relevant commits:

**Filtering Rules:**
- **py**: Includes commits with scope `py` or files in `py/`
- **mcp**: Includes commits with scope `mcp` or files in `mcp/`
- **ts**: Includes commits with scope `ts` or files in `ts/`
- **All packages**: Include commits affecting multiple packages (CI, docs, root-level files)

**GitHub Links:**
All changelog entries include clickable GitHub commit links with short hashes:
```markdown
- **py**: add feature ([abc1234](https://github.com/fideus-labs/ngff-zarr/commit/abc1234...))
```

**Custom Plugin:**
The filtering is implemented via a custom Commitizen plugin in `.commitizen/cz_ngff_zarr.py`.
To modify filtering logic, edit the `_should_include_for_*` methods in that file.

### Git Hook Installation

This project uses [prek](https://prek.j178.dev/) (a fast, Rust-based drop-in
replacement for pre-commit) to run the hooks declared in
`.pre-commit-config.yaml`. Install the Git shims with:

```bash
cd py && pixi run prek-install
```

The task runs `prek install --overwrite` so any existing shims (e.g. left
over from a previous `pre-commit install`) are replaced. `prek install` reads
`default_install_hook_types` from `.pre-commit-config.yaml`, so it installs
shims for:
- **commit-msg**: Validates commit message format
- **pre-commit**: Standard linting and formatting checks

## fidfab Workflows (Fabro)

[fidfab](https://github.com/fideus-labs/fidfab) workflows (`small`, `medium`,
`large`, `verify`) turn a goal into a verified, reviewed pull request in a
Docker sandbox: `fabro run small --environment ngff-zarr --goal "…"`. Setup,
the sandbox image and updating are in `docs/development.md` ("Agentic
development with fidfab"); fidfab's own constraints are in `fidfab/AGENTS.md`.

- `fidfab/` is a git subtree and `.fabro/workflows/` is generated from it by
  `scripts/fabro/sync.sh`. Edit neither by hand: a change to fidfab goes
  upstream and comes back with `git subtree pull`, then the sync. CI's
  `Fabro workflows` job fails when `.fabro/` is not what the sync generates.
- `docker/build.sh` builds the sandbox image `fidfab:ngff-zarr` (Node 26, warm
  pixi environments, Playwright browsers) and adds the Fabro environment
  `ngff-zarr` to the server's settings; it never restarts the server, which
  would interrupt runs in progress. `docker/smoke.sh` checks a built image.
  In a sandbox the pixi environments of `py/` (`test`, `lint`, `data`),
  `mcp/` (`dev`) and `ts/` are already installed for a checkout at
  `/workspace`.
- `fabro validate`, `fabro graph` and `fabro preflight` are not read-only: on a
  branch whose head `origin` does not have, each pushes that branch to `origin`
  without saying so (Fabro 0.423). Run them from a detached head.
- `docs/plans/` and `docs/roadmap/` hold the planning records of workflow runs,
  committed with the work. They are not documentation pages: `docs/conf.py`
  excludes them.

## Python Code Style Guidelines

- **Line length**: 88 characters (Ruff standard)
- **Imports**: Use absolute imports, group by standard/third-party/local
- **Types**: Use type hints, especially for public APIs
- **Naming**: snake_case for functions/variables, PascalCase for classes
- **Error handling**: Use specific exceptions, avoid bare except clauses
- **Docstrings**: Use for public functions/classes
- **Comments**: Minimal, focus on why not what

## Python Formatting Requirements (CRITICAL for AI Agents)

All Python code MUST pass `ruff format` and `ruff check` before committing.
The prek hooks enforce this automatically for local commits, but AI
coding agents that commit via GitHub (Copilot, etc.) bypass these hooks. This
causes a ping-pong cycle where human maintainers must repeatedly reformat
AI-written code.

**Before committing any Python changes, always run:**

```bash
pixi run --as-is lint      # from py/ directory — runs all prek hooks
```

Run it until it passes cleanly with no file modifications. If it modifies
files, stage the changes and run it again.

### Common AI Formatting Mistakes

AI agents frequently produce code that conflicts with `ruff format`. Follow
these conventions to prevent reformatting churn:

1. **No trailing whitespace on blank lines** — blank lines inside indented
   blocks must be completely empty (zero characters before the newline):
   ```python
   # WRONG — blank line has spaces:
   def foo():
       x = 1
       ····
       y = 2

   # RIGHT — blank line is truly empty:
   def foo():
       x = 1

       y = 2
   ```

2. **No backslash line continuations** — use parentheses instead:
   ```python
   # WRONG:
   assert img.shape == expected, \
       f"Shape mismatch: {img.shape}"

   # RIGHT:
   assert (
       img.shape == expected
   ), f"Shape mismatch: {img.shape}"
   ```

3. **No spaces around the `**` (power) operator**:
   ```python
   # WRONG:
   x = 2 ** i

   # RIGHT:
   x = 2**i
   ```

4. **Long lines (>88 chars) in assert statements** must use parenthesized
   form, not backslash continuations.

5. **Blank line after mid-function imports**:
   ```python
   # WRONG:
   from foo import Bar
   assert isinstance(x, Bar)

   # RIGHT:
   from foo import Bar

   assert isinstance(x, Bar)
   ```

## Key Python Conventions

- Use `pytest` for testing with fixtures in conftest.py
- Follow Ruff linting and formatting rules (see pyproject.toml [tool.ruff.lint])
- Use `dask.array` for large array processing
- Import from `.__about__` for version info
- Use `pathlib.Path` over os.path
- Pre-commit hooks enforce style automatically

## TypeScript Code Style Guidelines

- Oxfmt formatting (80 char line width, 2 space indent, semicolons, double
  quotes), configured in `ts/vite.config.ts`
- Strict TypeScript compiler options, including `erasableSyntaxOnly`: no
  `enum`, `namespace` or constructor parameter properties, so Node runs the
  `.ts` sources (and the worker thread entry) directly
- Relative imports keep their `.ts` extension; bare package names for
  dependencies; `node:` prefix for Node built-ins
- Tests: `test/**/*_test.ts`, `import { test } from "vite-plus/test"`,
  assertions from `test/_assert.ts` (the `@std/assert` signatures over
  `node:assert/strict`), filesystem helpers from `test/_fs.ts`

## Project-Specific Conventions

### Import Patterns

```python
# Python: Always import from .__about__ for version
from .__about__ import __version__

# Import core functions, not classes
from ngff_zarr import from_ome_zarr, to_ome_zarr, to_multiscales

# Documentation, lessons and docstring examples: alias the package as nz,
# so readers can tell its functions from NumPy's. Submodule imports
# (from ngff_zarr.v06.zarr_metadata import Axis) stay as they are.
import ngff_zarr as nz
multiscales = nz.from_ome_zarr("image.ome.zarr")

# TypeScript: Function-based exports (not classes)
import { fromOmeZarr } from "./io/from_ngff_zarr.ts";
import { toOmeZarr } from "./io/to_ngff_zarr.ts";
```

### Read/Write Function Names (CRITICAL for AI Agents)

`to_ome_zarr` / `from_ome_zarr` (Python) and `toOmeZarr` / `fromOmeZarr`
(TypeScript) are the names to use in new code, tests, docstrings, comments, and
documentation.

`to_ngff_zarr` / `from_ngff_zarr` and `toNgffZarr` / `fromNgffZarr` still exist
and still work: they are plain aliases bound to the same objects, kept so
existing callers keep running. They are not the names to write. New code that
uses them gets flagged in review.

The module and file names keep the historical spelling
(`py/ngff_zarr/to_ngff_zarr.py`, `ts/src/io/from_ngff_zarr.ts`), so a path is
not a naming violation; only the called function is.

### Configuration & Memory Management

- Global config via `ngff_zarr.config` (memory_target, task_target, cache_store)
- Large images automatically trigger disk caching via memory usage estimation
- Controlled by `config.memory_target` (default: 50% available memory)
- Chunking optimized for visualization: 128px (3D) or 256px (2D)

### Zarr Store Handling

```python
# Python: I/O is backed by zarrista (Rust zarrs); zarr-python is a test-only
# dependency used to verify round-trip compatibility of written stores.
# Pass paths, not store objects (zarr-python store objects raise TypeError):
to_ngff_zarr("image.ome.zarr", multiscales)  # local directory or .ozx path
from_ngff_zarr("image.ome.zarr")  # also: remote URLs, .zip/.ozx, dict mappings

# TypeScript: Auto-detects HTTP vs local paths
import { FetchStore, FileSystemStore } from "@zarrita/storage";
```

## Testing Infrastructure

- **Test Data**: the Hugging Face dataset `fideus-labs/ngff-zarr-test-data`,
  pinned to a commit by the `download-test-data` task of `py/pyproject.toml`,
  which downloads its archive `ngff-zarr-test-data.tar` with the `hf` CLI of
  the pixi `data` environment and extracts it into `py/test/data`
  (`py/test/_archive.py`), plus the oztest cases from GitHub
  (`py/test/_oztest.py`). The `test` tasks of `py/` and `ts/` depend on it;
  plain `pytest` and `npm test` do not. New data goes in a pull request on the
  dataset, with the archive repacked by `pixi run pack-test-data`: see "Update
  the test data" in `docs/development.md`
- **Fixtures**: `input_images` (`py/test/_data.py`) loads images from
  `test_data_dir`
- **Baseline Testing**: Compare outputs to known-good results
- **Version Skips**: Use `@pytest.mark.skipif(zarr_version < ...)` for version
  compatibility
- **Parametrized Tests**: Heavy use of `@pytest.mark.parametrize` for
  shape/chunk combinations

## Multi-Backend Support & Methods

```python
# Auto-detection in cli_input_to_ngff_image()
ConversionBackend.NGFF_ZARR     # Existing OME-Zarr
ConversionBackend.ITK           # Medical images via ITK
ConversionBackend.ITKWASM       # WebAssembly processing
ConversionBackend.TIFFFILE      # TIFF via tifffile

# Downsampling methods (in Methods enum)
Methods.ITKWASM_GAUSSIAN        # Default, web-compatible
Methods.ITK_GAUSSIAN           # Native ITK
Methods.DASK_IMAGE_GAUSSIAN    # scipy-based fallback
```

## Critical Integration Points

### MCP Server Tools (mcp/ngff_zarr_mcp/tools.py)

- `convert_to_ome_zarr()`: Main conversion function for AI agents
- `ConversionOptions`: Pydantic model for structured parameters
- `setup_dask_config()`: Configures dask for optimal performance
- Async/await patterns throughout for non-blocking operations

### RFC-4 Anatomical Orientation

```python
from ngff_zarr.rfc4 import LPS, RAS, AnatomicalOrientation, orientation_from_name
# Set NgffImage.axes_orientations, or pass orientation= to to_multiscales()
# (a preset name like "LPS"/"RAS" or a per-axis mapping). Anatomical
# orientation is written to the output automatically whenever it is present;
# there is no separate enable flag.
```

### Error Handling Patterns

- **TypeScript**: `zarrita` operations wrapped with version-specific fallbacks
- **Python**: Specific exceptions for zarr version compatibility issues
- **Rich Progress**: Use `NgffProgress` and `NgffProgressCallback` for CLI
  feedback
- **Store validation**: Always check for consolidated metadata first

## Cross-Component Communication

### TypeScript ↔ Python Equivalence

```typescript
// TypeScript (mirrors Python dataclasses)
export class NgffImage {
  data: LazyArray; // Equivalent to dask.array
  dims: string[]; // ["t", "c", "z", "y", "x"]
  scale: Record<string, number>;
  translation: Record<string, number>;
}
```

### MCP Server Integration

- Wraps core `ngff-zarr` functions for AI assistant access
- Provides format detection, validation, and optimization tools
- Uses Pydantic models for type-safe parameter validation

## Development Debugging

### Common Issues

1. **`TypeError` on store inputs** → Pass a path (str/Path), not a
   zarr-python store object; writes require local directory or `.ozx` paths
2. **Memory errors** → Check `config.memory_target`, enable caching
3. **TypeScript import errors** → Use relative imports with `.ts` extension
4. **Test fixture failures** → Run `pixi run download-test-data` from `py/`

### Performance Optimization

- Writes always use zarrista's fast direct-write path; `use_tensorstore` is a
  deprecated no-op kept for backwards compatibility (raises DeprecationWarning)
- Use `chunks_per_shard` for zarr v3 sharding
- Set appropriate `chunks` parameter for your use case

## Essential Files for Understanding

- **`py/ngff_zarr/to_ngff_zarr.py`** - Core write implementation
- **`py/ngff_zarr/to_multiscales.py`** - Downsampling pipeline
- **`ts/src/io/from_ngff_zarr.ts`** - TypeScript read implementation
- **`py/test/_data.py`** - Test infrastructure and baselines

## Agent Instructions

- When problem-solving Python issues, write temporary test scripts and run them
  with `pixi run --as-is -e test python debug_script.py`, for example. Or, run individual tests
  with `pixi run --as-is -e test pytest tests/test_*.py`. Do not try to use
  `pixi run --as-is pytest ...` or `pixi run --as-is python -c '<command>'` as these will not
  work correctly.
