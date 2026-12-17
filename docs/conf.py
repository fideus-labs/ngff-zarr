# SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC
# SPDX-License-Identifier: MIT
# Configuration file for the Sphinx documentation builder.
#
# For the full list of built-in configuration values, see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Project information -----------------------------------------------------
# https://www.sphinx-doc.org/en/master/usage/configuration.html#project-information

import hashlib
import shutil
import subprocess
import sys
from datetime import date
from pathlib import Path

from jupyter_cache import get_cache
from sphinx.errors import ExtensionError

project = "ngff-zarr"
copyright = f"{date.today().year}, Fideus Labs LLC"
author = "Matt McCormick"

extensions = [
    "sphinx.ext.autosummary",
    "autodoc2",
    # MyST-NB is the MyST parser plus notebooks: it loads myst_parser itself.
    "myst_nb",
    "jupyterlite_sphinx",
    "sphinx.ext.intersphinx",
    "sphinx_copybutton",
    "sphinxext.opengraph",
    "sphinx_design",
]

myst_enable_extensions = ["colon_fence", "fieldlist"]
# Generate GitHub-style anchors for headings so `.md#heading` cross-references
# resolve (used by faq.md, installation.md, python.md, rfc5.md, tiff.md).
myst_heading_anchors = 3

# -- The tutorial: lessons that are pages and notebooks -----------------------
# Each lesson under tutorial/ is a MyST-NB text notebook. The build runs it on
# CPython and shows its output on the page (myst_nb), and publishes it as a
# notebook on a JupyterLite site under lite/, where it runs on Pyodide
# (jupyterlite_sphinx). See "The tutorial" in development.md.


_DOCS = Path(__file__).resolve().parent
_LESSON_CACHES = _DOCS / "_build" / ".jupyter_cache"


def _lesson_cache():
    """The lessons' jupyter-cache, named after a digest of py/ngff_zarr."""
    package = _DOCS.parent / "py" / "ngff_zarr"
    digest = hashlib.sha256()
    for path in sorted(package.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts:
            digest.update(path.relative_to(package).as_posix().encode() + b"\0")
            digest.update(path.read_bytes())
    return str(_LESSON_CACHES / digest.hexdigest()[:16])


# "cache" keeps each lesson's outputs and runs a lesson again when its code
# changed. jupyter-cache keys a lesson on its code cells only, so the cache is
# also named after the package: a change to py/ngff_zarr changes this setting,
# which makes Sphinx read every page again, and every lesson runs in the new,
# empty cache. A clean build, like Read the Docs', runs every lesson. A cell
# that raises fails the build instead of publishing a traceback.
nb_execution_cache_path = _lesson_cache()
nb_execution_mode = "cache"
nb_execution_timeout = 300
nb_execution_raise_on_error = True
nb_execution_show_tb = True
# Run each lesson in a scratch directory, in case one writes to its working
# directory (the lessons write to a tempfile.TemporaryDirectory(); see
# development.md).
nb_execution_in_temp = True
nb_merge_streams = True
# The lessons name JupyterLite's Pyodide kernel, "python", so that a notebook
# starts there without asking; the build runs them with ipykernel.
nb_kernel_rgx_aliases = {"python": "python3"}

# Leave .ipynb sources alone, drop the cells that only make sense on a page
# (tagged "jupyterlite_sphinx_strip") from the published notebooks, and stage
# the notebooks under _build/ instead of in the source tree.
jupyterlite_bind_ipynb_suffix = False
strip_tagged_cells = True
jupyterlite_content_dir = "_build/jupyterlite_contents"

# sphinxext-opengraph draws social cards whenever matplotlib is importable,
# which the lessons now make it.
ogp_social_cards = {"enable": False}

templates_path = ["_templates"]
# docs/validation/ is a structured DocGraph artifact (YAML front matter +
# [[wiki-link]] cross-references) for graph navigation, not Sphinx pages, so it
# is excluded from the MyST/Sphinx build.
# docs/plans/ and docs/roadmap/ hold the planning records of fidfab workflow
# runs, committed with the work; they are not pages of the site either.
# tutorial/*.ipynb are the notebooks a reader makes from the lessons with
# jupytext (tutorial/index.md): myst_nb reads .ipynb too, and Sphinx would
# build a reader's notebook in place of the lesson of the same name.
exclude_patterns = [
    "_build",
    "Thumbs.db",
    ".DS_Store",
    "validation/*",
    "plans",
    "roadmap",
    "tutorial/*.ipynb",
]

autodoc2_packages = [
    {
        "path": "../py/ngff_zarr",
        "exclude_files": ["__about__.py"],
    },
]
autodoc2_render_plugin = "myst"

maximum_signature_line_length = 80

intersphinx_mapping = {
    "python": ("https://docs.python.org/3/", None),
    "itkwasm": ("https://itkwasm.readthedocs.io/en/latest/", None),
    "dask": ("https://docs.dask.org/en/stable/", None),
}

html_theme = "furo"
html_static_path = ["_static"]
html_logo = "_static/logo.png"
html_favicon = "_static/favicon.png"
html_title = f"{project}"

# Furo options
html_theme_options = {
    "top_of_page_button": "edit",
    "source_repository": "https://github.com/thewtex/ngff-zarr",
    "source_branch": "main",
    "source_directory": "docs",
}


def _lessons_to_stage(app, env, added, changed, removed):
    """Read a lesson again when its notebook is not staged.

    jupyterlite_sphinx empties its staging directory when a build starts and
    fills it while a page with a ``notebooklite`` directive is read. A page
    Sphinx finds up to date is not read, so every build but the first would
    publish a JupyterLite site without the notebooks. Reading a lesson again is
    cheap: its outputs come from the cache.
    """
    staged = Path(app.srcdir) / app.config.jupyterlite_content_dir
    outdated = []
    for notebook in getattr(env, "jupyterlite_notebooks", ()):
        docname = env.path2doc(notebook)
        target = staged / Path(notebook).relative_to(app.srcdir)
        if docname in env.found_docs and not target.with_suffix(".ipynb").exists():
            outdated.append(docname)
    return outdated


def _merge_lessons(app, env, docnames, other):
    """Keep the lessons that the workers of a parallel read (``-j``) found.

    Sphinx merges a worker's environment only as far as the extensions ask,
    and jupyterlite_sphinx does not ask for its ``jupyterlite_notebooks``:
    without this, ``_lessons_to_stage`` would find no lessons after a parallel
    build.
    """
    notebooks = getattr(other, "jupyterlite_notebooks", set())
    if notebooks:
        known = getattr(env, "jupyterlite_notebooks", set())
        env.jupyterlite_notebooks = known | notebooks


def _create_lesson_cache(app, env, docnames):
    """Create the lessons' jupyter-cache before the workers of ``-j`` start.

    jupyter-cache makes its database the first time a lesson opens it. Workers
    that open a new cache together race: one finds the file another has just
    made and skips making the tables, or both make them, and the build fails on
    a missing or a duplicate table. Here the main process makes it first.

    The caches of other versions of the package are deleted here too, and not
    when this file is read: a build that runs no lesson, such as one with
    ``-D nb_execution_mode=off``, keeps them.
    """
    if env.mystnb_config.execution_mode != "cache":
        return
    cache = Path(env.mystnb_config.execution_cache_path).resolve()
    if cache.parent == _LESSON_CACHES:
        for stale in _LESSON_CACHES.glob("*"):
            if stale != cache:
                if stale.is_dir():
                    shutil.rmtree(stale)
                else:
                    stale.unlink()
    get_cache(str(cache)).db.dispose()


def _bundle_wheel(app):
    """Build the wheel of this checkout and give it to the JupyterLite site.

    A lesson installs ngff-zarr with piplite, which looks in the site's own
    index before PyPI: the notebooks run the code these docs describe. The
    build backend, hatchling, comes with the docs extra, so the build runs
    without build isolation and needs no network.
    """
    if app.builder.format != "html":
        return
    wheels = Path(app.doctreedir) / "jupyterlite_wheels"
    shutil.rmtree(wheels, ignore_errors=True)
    package = Path(app.confdir).parent / "py"
    pip_wheel = [sys.executable, "-m", "pip", "wheel", "--no-deps"]
    result = subprocess.run(
        [*pip_wheel, "--no-build-isolation", "--wheel-dir", str(wheels), str(package)],
        capture_output=True,
        text=True,
        check=False,
    )
    built = sorted(wheels.glob("ngff_zarr-*.whl"))
    if result.returncode or len(built) != 1:
        msg = f"could not build the ngff-zarr wheel for the JupyterLite site:\n{result.stdout}{result.stderr}"
        raise ExtensionError(msg)
    options = dict(app.config.jupyterlite_build_command_options or {})
    options["piplite-wheels"] = str(built[0])
    app.config.jupyterlite_build_command_options = options


def setup(app):
    app.connect("env-get-outdated", _lessons_to_stage)
    app.connect("env-merge-info", _merge_lessons)
    app.connect("env-before-read-docs", _create_lesson_cache)
    app.connect("builder-inited", _bundle_wheel)
