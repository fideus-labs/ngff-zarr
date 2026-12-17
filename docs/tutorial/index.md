<!-- SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC -->
<!-- SPDX-License-Identifier: MIT -->
# 🎓 Tutorial: Working with OME-Zarr

OME-Zarr is a file format for images that are too large to treat as one file:
whole brains at cellular resolution, time series, plates of thousands of
wells. It stores an image as a pyramid of resolution levels, each cut into
chunks that can be read on their own, from a disk or over the web.

This tutorial is five lessons on what is inside an OME-Zarr, how to read one,
how to make figures of one and how to create one. The lessons use ngff-zarr,
NumPy and matplotlib. Every lesson is a notebook that
[runs in your browser](#run-a-lesson), with nothing to install.

It is written for scientists and developers who work with images and know
some Python and NumPy. It assumes no knowledge of Zarr.

## What you will learn

- What the parts of an OME-Zarr are, and how to read its metadata.
- How the same store can live in memory, in a directory, in one file or
  behind a web address.
- How to open an image far larger than memory, choose a resolution level and
  read only the region you need.
- How to make figures with physical axes, a stated display window and
  projections, with matplotlib.
- How to create a multiscale OME-Zarr from an array, with a downsampling
  method and a layout that suit the data.

## Lessons

1. [The structure of an OME-Zarr](structure.md): write a small image and take
   the store apart, file by file. OME-Zarr 0.5 on Zarr v3 beside 0.4 on Zarr
   v2. Validation.
2. [Storage backends](storage.md): a store is a mapping from keys to bytes. A
   dictionary, a directory, shards, a single `.ozx` file and an S3 bucket.
3. [Reading OME-Zarr data](reading.md): a 637 GB mouse brain, opened in
   seconds. Lazy arrays, positions and indices, and what a read costs in
   chunks.
4. [Visualizing OME-Zarr with matplotlib](visualization.md): slices,
   display windows, projections and details of an MRI of a human brainstem.
5. [Creating OME-Zarr](creating.md): from an array to a validated pyramid.
   Scale factors, downsampling methods for intensities and for labels,
   versions and layouts.

Each lesson states its learning objectives, has figures to read and ends with
two exercises and their solutions. The lessons build on each other, and each
one also runs on its own.

```{toctree}
:hidden:
:maxdepth: 1

structure.md
storage.md
reading.md
visualization.md
creating.md
```

## Run a lesson

Each lesson has a button, **Run this lesson in your browser**. It opens the
page as a Jupyter notebook in [JupyterLite](https://jupyterlite.readthedocs.io/).
The code runs on [Pyodide](https://pyodide.org/), Python compiled to
WebAssembly, in your browser tab. Nothing is installed on your computer, no
server runs your code and there is no account.

In the notebook, run a cell with Shift+Enter, or all of them with
*Run > Run All Cells*. The first cell takes the longest, because it downloads
Python and the packages. A solution is a collapsed cell that shows its first
line: click it to open it. Change the code and run it again; your edits are
kept in your browser's storage, not on a server.

**What your browser needs.** Chrome or Edge 137 or later, Firefox 153 or
later, or Safari 27 or later. ngff-zarr on Pyodide waits for the network with
a WebAssembly feature, JSPI, that older browsers lack:
[ngff-zarr on Pyodide](../pyodide.md) has the details.

**What the page downloads.** The notebook fetches Pyodide and its packages
from the jsDelivr CDN, Python packages from PyPI, ngff-zarr's JavaScript
package from esm.sh, and the pixels of the two images below from public
Amazon S3 buckets. ngff-zarr itself comes with this site: the lessons run the
version these pages document.

### On your own computer

The lessons are [MyST Markdown notebooks](https://jupytext.readthedocs.io/)
in the [`docs/tutorial`](https://github.com/fideus-labs/ngff-zarr/tree/main/docs/tutorial)
directory of the repository. With Python 3.11 or later:

```shell
pip install "ngff-zarr[remote,validate]" matplotlib jupyterlab jupytext
git clone https://github.com/fideus-labs/ngff-zarr
cd ngff-zarr/docs/tutorial
jupytext --to ipynb --set-kernel python3 \
    structure.md storage.md reading.md visualization.md creating.md
jupyter nbconvert --to notebook --inplace \
    --TagRemovePreprocessor.enabled=True \
    --TagRemovePreprocessor.remove_cell_tags=jupyterlite_sphinx_strip \
    *.ipynb
jupyter lab
```

The `nbconvert` command removes the cells that only belong on the web page:
the button and the notes that link to other pages of this site.

The first four lessons fetch pixels or metadata of the images below over the
network. The lesson on creating OME-Zarr works offline.

## The images

The lessons read two published images. Both datasets are under the
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) licence, and the
lessons read them where their authors published them.

- **A mouse brain imaged with a light-sheet microscope**, 637 GB, OME-Zarr
  0.4. Acquisition `SmartSPIM_631680_2022-09-09_13-52-33`, channel
  `Ex_647_Em_690`, from
  [Allen Institute for Neural Dynamics - Mouse Neuroanatomy and Physiology Data](https://registry.opendata.aws/allen-nd-open-data/)
  in the Registry of Open Data on AWS.
- **A magnetic resonance image of a human brainstem**, *ex vivo*, with voxels
  of 50 µm, OME-Zarr 0.6. From Johnson, G. Allan; Calabrese, Evan; Ghosh,
  Satrajit (2022), *MRI of human ex vivo brainstem*,
  [DANDI Archive, dandiset 000243](https://dandiarchive.org/dandiset/000243).

The other images are made by the lessons themselves.

## Further reading

- Moore, J., *et al.* (2023). OME-Zarr: a cloud-optimized bioimaging file
  format with international community support. *Histochemistry and Cell
  Biology* 160, 223–251. <https://doi.org/10.1007/s00418-023-02209-1>
- Moore, J., *et al.* (2021). OME-NGFF: a next-generation file format for
  expanding bioimaging data-access strategies. *Nature Methods* 18,
  1496–1498. <https://doi.org/10.1038/s41592-021-01326-w>
- McCormick, M., Soltwedel, J., Vierdag, W.-M., Boussot, V., & Moore, J.
  (2026). ngff-zarr: A Lean and Kind OME-Zarr Toolkit for Bioimaging.
  *Proceedings of the 25th Python in Science Conference*, 295–302.
  <https://doi.org/10.25080/gewj5574>
- [The OME-Zarr specification](https://ngff.openmicroscopy.org/) and its
  [requests for comments](https://ngff.openmicroscopy.org/rfc/), where the
  format changes: coordinate systems and transformations
  ([RFC-5](https://ngff.openmicroscopy.org/rfc/5/)) and the single-file
  `.ozx` ([RFC-9](https://ngff.openmicroscopy.org/rfc/9/)) among them.
- [The Zarr v3 specification](https://zarr-specs.readthedocs.io/en/latest/v3/core/index.html),
  for chunks, codecs and shards.
- In this documentation: the [Python interface](../python.md), the
  [downsampling methods](../methods.md), the
  [specification features](../spec_features.md) ngff-zarr supports and
  [ngff-zarr on Pyodide](../pyodide.md).

## Credits

This tutorial updates and extends
[Working with OME-Zarr NGFF](https://github.com/InsightSoftwareConsortium/GetYourBrainTogether/tree/main/HCK02_2023_Allen_Institute_Hybrid/Tutorials/WorkingWithOMEZarrNGFF),
a tutorial that Matt McCormick taught at the Get Your Brain Together
hackathon HCK02, held at the Allen Institute in 2023. Its code is under the
Apache-2.0 licence and its text and images under CC BY 4.0.

The first four lessons follow the outline of that tutorial and read the same
two public images. They were written anew for the libraries and the versions
of the format in use today: no text, code or figure is copied. The lesson on
creating OME-Zarr is new.
