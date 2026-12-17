<!-- SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC -->
<!-- SPDX-License-Identifier: MIT -->
# ngff-zarr

[![PyPI - Version](https://img.shields.io/pypi/v/ngff-zarr.svg)](https://pypi.org/project/ngff-zarr)
[![PyPI - Python Version](https://img.shields.io/pypi/pyversions/ngff-zarr.svg)](https://pypi.org/project/ngff-zarr)
[![Python CI Testing](https://github.com/fideus-labs/ngff-zarr/actions/workflows/python.yml/badge.svg)](https://github.com/fideus-labs/ngff-zarr/actions/workflows/python.yml)
[![npm - Version](https://img.shields.io/npm/v/@fideus-labs/ngff-zarr.svg)](https://www.npmjs.com/package/@fideus-labs/ngff-zarr)
[![Typescript CI Testing](https://github.com/fideus-labs/ngff-zarr/actions/workflows/typescript.yml/badge.svg)](https://github.com/fideus-labs/ngff-zarr/actions/workflows/typescript.yml)
[![MCP CI Testing](https://github.com/fideus-labs/ngff-zarr/actions/workflows/mcp-ci.yml/badge.svg)](https://github.com/fideus-labs/ngff-zarr/actions/workflows/mcp-ci.yml)
[![DOI](https://img.shields.io/badge/DOI-10.25080%2Fgewj5574-blue)](https://doi.org/10.25080/gewj5574)
[![Documentation Status](https://readthedocs.org/projects/ngff-zarr/badge/?version=latest)](https://ngff-zarr.readthedocs.io/en/latest/?badge=latest)
[![Give it a star!](https://img.shields.io/github/stars/fideus-labs/ngff-zarr?style=social)](https://github.com/fideus-labs/ngff-zarr)

A lean and kind
[Open Microscopy Environment (OME) Next Generation File Format (NGFF) Zarr implementation](https://ngff.openmicroscopy.org/latest/),
[OME-Zarr](https://link.springer.com/article/10.1007/s00418-023-02209-1).

## ✨ Features

- A [tutorial](./tutorial/index.md) whose lessons run in your browser
- Minimal dependencies
- Work with arbitrary Zarr store types
- Lazy, parallel, and web ready -- no local filesystem required
- Process extremely large datasets
- Conversion of most bioimaging file formats
- Multiple downscaling methods
- Supports Python>=3.11
- Reads OME-Zarr v0.1 to v0.6 into simple Python data classes with Dask arrays
- Optional OME-Zarr data model validation during reading
- Writes OME-Zarr v0.4 to v0.6
- v0.6 adds RFC-5 coordinate systems and transformations
- [Sharded Zarr] stores
- Zarr I/O backed by [zarrista] / Rust [zarrs] (Python) or zarrita
  (TypeScript) -- no zarr-python dependency; OME-Zarr 0.4 (Zarr v2) outputs
  stay readable by zarr-python 2 and 3, and 0.5+ (Zarr v3) by zarr-python 3
- [Anatomical orientation metadata](./rfc4.md) (RFC-4)
- [Coordinate systems and transformations](./rfc5.md) (RFC-5)
- **OME-Zarr Zip (.ozx) file support** for single-file OME-Zarr datasets (RFC-9)
- **High Content Screening (HCS) support** for plate and well data
- **TIFF/OME-TIFF support** with automatic metadata extraction and multi-series conversion
- **Leica Image Format (LIF) support** for Leica microscopy data
- **Model Context Protocol (MCP) server** for AI agent integration

## Citation

If you use ngff-zarr in your work, please cite the
[SciPy Proceedings paper](https://doi.org/10.25080/gewj5574):

> McCormick, M., Soltwedel, J., Vierdag, W.-M., Boussot, V., & Moore, J.
> (2026). ngff-zarr: A Lean and Kind OME-Zarr Toolkit for Bioimaging. In
> _Proceedings of the 25th Python in Science Conference_ (pp. 295-302).
> https://doi.org/10.25080/gewj5574

```bibtex
@inproceedings{mccormick2026ngffzarr,
  title     = {ngff-zarr: A Lean and Kind OME-Zarr Toolkit for Bioimaging},
  author    = {McCormick, Matt and Soltwedel, Johannes and Vierdag, Wouter-Michiel and Boussot, Valentin and Moore, Josh},
  booktitle = {Proceedings of the 25th Python in Science Conference},
  pages     = {295--302},
  year      = {2026},
  doi       = {10.25080/gewj5574},
}
```

The same reference is in [`CITATION.cff`](https://github.com/fideus-labs/ngff-zarr/blob/main/CITATION.cff), which GitHub shows as
"Cite this repository".

```{toctree}
:maxdepth: 2

quick_start.md
tutorial/index.md
installation.md
python.md
pyodide.md
typescript.md
cli.md
mcp.md
rfc4.md
rfc5.md
hcs.md
spec_features.md
itk.md
methods.md
faq.md
development.md
```

```{toctree}
:maxdepth: 2
:caption: 🔀 Migration Guides

migration_guides/v0-43_to_v0-44.md
```

```{toctree}
:maxdepth: 3
:caption: 📖 Reference

apidocs/index.rst
```

[Sharded Zarr]: https://zarr.dev/zeps/accepted/ZEP0002.html
[zarrista]: https://github.com/developmentseed/zarrista
[zarrs]: https://zarrs.dev/
