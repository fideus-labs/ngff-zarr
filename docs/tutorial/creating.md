---
file_format: mystnb
kernelspec:
  name: python
  display_name: Python (Pyodide)
  language: python
---
<!-- SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC -->
<!-- SPDX-License-Identifier: MIT -->

# 🏗️ Creating OME-Zarr

+++ {"tags": ["jupyterlite_sphinx_strip"]}

```{notebooklite} creating.md
:new_tab: True
:new_tab_button_text: Run this lesson in your browser
```

+++

The other lessons read OME-Zarr. This one makes it, from a NumPy array to a
validated multiscale store, in three steps: say what the array means, make the
coarser levels, write. Each step has a decision in it that a reader of your
data will live with.

**Learning objectives.** After this lesson you can:

- describe an array as an image: its dimensions, voxel size, position and
  units,
- build a pyramid with scale factors, per axis where the voxels are not cubes,
- choose a downsampling method for intensities and another for labels,
- write the store in a version and a layout you chose, and check the result.

```{code-cell} python
:tags: [remove-cell]

import sys

if sys.platform == "emscripten":
    import warnings

    import piplite

    await piplite.install(["ngff-zarr", "matplotlib", "jsonschema"])
    # itkwasm-downsample-emscripten calls a Pyodide method that is deprecated.
    warnings.filterwarnings("ignore", message="JsProxy.as_object_map")
```

```{code-cell} python
import json
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import ngff_zarr as nz
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
```

## From an array to an image

The array of this lesson is a test pattern: rings that get finer away from the
centre, down to one ring every four pixels at the edge. It will show what
downsampling does to fine detail.

```{code-cell} python
size = 512
y, x = np.mgrid[:size, :size] - size / 2
rings = np.cos(np.pi * (x**2 + y**2) / (2 * size))
pattern = np.round(127.5 + 127.5 * rings).astype(np.uint8)
pattern.shape, pattern.dtype
```

An array is numbers in a grid. It does not say which axis is which, how large
a pixel is, or where the grid lies. `nz.to_ngff_image` adds that:

```{code-cell} python
image = nz.to_ngff_image(
    pattern,
    dims=["y", "x"],
    scale={"y": 0.5, "x": 0.5},
    translation={"y": 0.0, "x": 0.0},
    axes_units={"y": "micrometer", "x": "micrometer"},
    name="rings",
)
print(image.data)
print(image.dims, image.scale, image.translation, image.axes_units)
```

- `dims` names the axes, from `t`, `c`, `z`, `y` and `x`.
- `scale` is the size of a pixel along each axis, and `axes_units` its unit.
- `translation` is the position of the centre of the first pixel.

The pixels became a Dask array, so the same call takes an array that does not
fit in memory. Leave these arguments out and the image gets a scale of one, a
translation of zero and no unit: a valid file that tells its reader nothing.
The acquisition knows these numbers. Write them down while you have them.

## A pyramid

`nz.to_multiscales` makes the coarser levels. `scale_factors` lists how much
smaller each one is than the original:

```{code-cell} python
multiscales = nz.to_multiscales(image, scale_factors=[2, 4, 8], chunks=128)

for number, level in enumerate(multiscales.images):
    shape, scale, translation = (
        level.data.shape,
        level.scale["x"],
        level.translation["x"],
    )
    print(
        f"level {number}: {shape}  scale {scale:g} µm  translation {translation:g} µm"
    )
```

The scale doubles from level to level, as expected. The translation changes
too, though the image did not move. A pixel of level 1 stands for two pixels of
level 0, so its centre lies between their centres:

```{code-cell} python
fig, ax = plt.subplots(figsize=(7, 2.1), layout="constrained")
for row, level in enumerate(multiscales.images[:3]):
    width, first = level.scale["x"], level.translation["x"]
    centres = first + width * np.arange(round(4 / width))
    ax.barh(
        [row] * len(centres),
        width,
        left=centres - width / 2,
        height=0.6,
        color="#257de0",
        alpha=0.25,
        edgecolor="white",
        linewidth=2,
    )
    ax.plot(centres, [row] * len(centres), "o", color="#257de0", markersize=6)
    ax.annotate(
        f"first centre at {first:g}",
        (centres[-1] + width / 2, row),
        xytext=(8, 0),
        textcoords="offset points",
        va="center",
    )
ax.set_yticks(range(3), ["level 0", "level 1", "level 2"])
ax.invert_yaxis()
ax.set_xlim(-0.5, 6.2)
ax.set_xticks(np.arange(0, 4.5, 0.5))
ax.spines[["top", "right", "left"]].set_visible(False)
ax.tick_params(left=False)
ax.set_xlabel("x (µm)")
ax.set_title("The first pixels of three levels and their centres", fontsize=10)
plt.show()
```

All three rows cover the same stretch, from −0.25 to 3.75 µm. That is what a
correct pyramid looks like: a viewer that switches levels shows the same place.
A pyramid that keeps a translation of zero at every level shifts a little at
each switch, a common fault in hand-made metadata.

Each level is chunked for viewing: `chunks=128` here, and by default 256 for a
2D image and 128 for a 3D one.

## How many pixels become one: the method

The method decides how the pixels of a block are combined into one. Three ways
to make this image four times smaller:

```{code-cell} python
factor = 4
shrunk = nz.to_multiscales(
    image, scale_factors=[factor], method=nz.Methods.ITKWASM_BIN_SHRINK
)
smoothed = nz.to_multiscales(
    image, scale_factors=[factor], method=nz.Methods.ITKWASM_GAUSSIAN
)

panels = {
    "the array, 512 × 512": pattern,
    "every 4th pixel": pattern[::factor, ::factor],
    "ITKWASM_BIN_SHRINK": np.asarray(shrunk.images[1].data),
    "ITKWASM_GAUSSIAN": np.asarray(smoothed.images[1].data),
}

fig, axes = plt.subplots(1, 4, figsize=(10.5, 2.9), layout="constrained")
for ax, (title, panel) in zip(axes, panels.items()):
    ax.imshow(panel, cmap="gray", vmin=0, vmax=255)
    ax.set_axis_off()
    ax.set_title(title, fontsize=10)
plt.show()
```

The array has one set of rings. Taking every fourth pixel draws nine. A grid
of 128 pixels cannot hold rings finer than two of its pixels, and detail that
is left in anyway comes back as a coarse pattern that was never there. This is
*aliasing*, and in a real image it looks like texture or like structure.

The two methods remove the fine detail before they resample:

- `ITKWASM_BIN_SHRINK` averages each block of 4 × 4 pixels, which is what a
  detector with larger pixels would have recorded. It is fast, and faint
  ghosts of the false rings remain.
- `ITKWASM_GAUSSIAN`, the default, smooths with a Gaussian matched to the
  factor and leaves the least. Past the rings the new grid can hold, the
  image is close to an even grey, which is the honest answer.

[The page on methods](https://ngff-zarr.readthedocs.io/en/latest/methods.html)
lists them all.

## Labels are not intensities

A segmentation is stored as a *label image*: each pixel holds the number of
the object it belongs to. Here are twelve cells, with the ids 20, 40, and so on
up to 240:

```{code-cell} python
rng = np.random.default_rng(7)
seeds = rng.uniform(0, 256, (12, 2))
rows, columns = np.mgrid[:256, :256]
distance = (rows[..., None] - seeds[:, 0]) ** 2 + (
    columns[..., None] - seeds[:, 1]
) ** 2
labels = (20 * (distance.argmin(axis=-1) + 1)).astype(np.uint8)

cells = nz.to_ngff_image(labels, dims=["y", "x"], name="cells")
ids = np.unique(labels)
print(ids)
```

Averaging two intensities gives an intensity. Averaging cell 20 and cell 240
gives 130, which is no cell at all. Downsample the labels with each method and
mark the pixels whose value is not one of the twelve ids:

```{code-cell} python
methods = (
    nz.Methods.ITKWASM_GAUSSIAN,
    nz.Methods.ITKWASM_BIN_SHRINK,
    nz.Methods.ITKWASM_LABEL_IMAGE,
)
downsampled = {"the labels, 256 × 256": labels}
for method in methods:
    pyramid = nz.to_multiscales(cells, scale_factors=[4], method=method)
    downsampled[method.name] = np.asarray(pyramid.images[1].data)
assert not np.isin(downsampled["ITKWASM_GAUSSIAN"], ids).all()
assert not np.isin(downsampled["ITKWASM_BIN_SHRINK"], ids).all()
assert np.isin(downsampled["ITKWASM_LABEL_IMAGE"], ids).all()

orange = ListedColormap(["#f47230"])
fig, axes = plt.subplots(1, 4, figsize=(10.5, 3.4), layout="constrained")
for ax, (title, level) in zip(axes, downsampled.items()):
    ax.imshow(level, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    invented = np.ma.masked_where(np.isin(level, ids), np.ones(level.shape))
    ax.imshow(invented, cmap=orange, interpolation="nearest")
    ax.set_axis_off()
    ax.set_title(f"{title}\n{len(np.unique(level))} distinct values", fontsize=10)
fig.legend(
    handles=[Patch(color="#f47230", label="a value that is no cell's id")],
    loc="outside lower center",
    frameon=False,
)
plt.show()
```

The two intensity methods draw a seam of invented values along every border.
Here they are easy to count, because the ids are far apart. With ids 1, 2, 3
the invented values would be the ids of other cells, and nothing would look
wrong until a cell turned up in two places.

`ITKWASM_LABEL_IMAGE` gives each new pixel one of the labels around it, by a
vote in which the pixels nearest its centre count most, so every value is one
of the original twelve. The winner is not always the most frequent label of
the 4 × 4 pixels it replaces; `DASK_IMAGE_MODE` picks that one. Use either, or
another of the label methods, for anything whose numbers are names: label
images, masks, class maps.

## Voxels that are not cubes

A stack from a microscope often has planes further apart than its pixels.
This one has 40 planes 2 µm apart, of pixels of 0.5 µm:

```{code-cell} python
z, y, x = np.mgrid[:40, :256, :256]
waves = np.cos(x / 9) * np.cos(y / 13) * np.cos(z / 5)
stack = nz.to_ngff_image(
    np.round(127.5 + 127.5 * waves).astype(np.uint8),
    dims=["z", "y", "x"],
    scale={"z": 2.0, "y": 0.5, "x": 0.5},
    axes_units=dict.fromkeys("zyx", "micrometer"),
    name="stack",
)


def describe(pyramid):
    """Print the shape and the voxel size of each level."""
    for number, level in enumerate(pyramid.images):
        voxel = " × ".join(f"{level.scale[dim]:g}" for dim in level.dims)
        print(f"level {number}: {level.data.shape}  voxels of {voxel} µm")


describe(nz.to_multiscales(stack, scale_factors=[2, 4, 8], chunks=32))
```

A whole number applies to every axis alike. The voxels stay four times as tall
as they are wide at every level, and the last level has five planes left. A
scale factor can instead be a dictionary with a factor for each axis:

```{code-cell} python
describe(nz.to_multiscales(stack, scale_factors=[{"z": 1, "y": 2, "x": 2}], chunks=32))
```

## Write the store

`nz.to_ome_zarr` writes a pyramid. The decisions left are the version of the
format and the layout of the files:

```{code-cell} python
scratch = tempfile.TemporaryDirectory()
work = Path(scratch.name)

nz.to_ome_zarr(work / "rings.ome.zarr", multiscales)
nz.to_ome_zarr(work / "rings_sharded.ome.zarr", multiscales, chunks_per_shard=2)
nz.to_ome_zarr(work / "rings_v04.ome.zarr", multiscales, version="0.4")
nz.to_ome_zarr(work / "rings.ozx", multiscales)
stores = sorted(work.iterdir())

print(f"{'store':24}{'files':>6}{'kB':>6}")
for store in stores:
    files = [path for path in store.rglob("*") if path.is_file()] or [store]
    kilobytes = sum(path.stat().st_size for path in files) / 1000
    print(f"{store.name:24}{len(files):6}{kilobytes:6.0f}")

root = json.loads((work / "rings.ome.zarr" / "zarr.json").read_text())
assert root["attributes"]["ome"]["version"] == "0.5"
```

- **Version.** The default is OME-Zarr 0.5, on Zarr v3. Write `version="0.4"`,
  on Zarr v2, for a reader that has not moved on yet. Shards are a feature of
  Zarr v3 and an `.ozx` file holds Zarr v3 only, so `nz.to_ome_zarr` refuses
  both with 0.4.
- **Chunks** come from the pyramid: they are the `chunks` given to
  `nz.to_multiscales`.
- **Shards** pack several chunks into one file. `chunks_per_shard=2` puts
  2 × 2 chunks in each.
- A path that ends in `.ozx` gives a single zipped file.

[The lesson on storage](https://ngff-zarr.readthedocs.io/en/latest/tutorial/storage.html)
weighs these layouts against each other.

## Read it back

A store is finished when it has been read. `validate=True` checks the metadata
against the schema of the specification, and the pixels and the geometry
should come back as they went in:

```{code-cell} python
for store in stores:
    back = nz.from_ome_zarr(store, validate=True)
    for written, read in zip(multiscales.images, back.images, strict=True):
        assert np.array_equal(np.asarray(written.data), np.asarray(read.data))
        assert (written.scale, written.translation) == (read.scale, read.translation)
        assert written.axes_units == read.axes_units
    print(f"{store.name}: {len(back.images)} levels, valid and identical")
```

+++ {"tags": ["jupyterlite_sphinx_strip"]}

:::{seealso}
An image in a file needs no code. The [command line interface](../cli.md)
converts TIFF, DICOM, NRRD and many other formats, with the same choices of
scale factors, method, chunks and version:
`ngff-zarr -i image.tif -o image.ome.zarr`.
:::

+++

## Exercises

### 1. A pyramid for thick slices

Make a pyramid of `stack` with three coarser levels in which the voxels become
cubes first, and all three axes are halved only after that. Then call
`nz.to_multiscales(stack, chunks=32)`, with no scale factors. What does it
choose?

```{code-cell} python
---
tags: [hide-cell]
mystnb:
  code_prompt_show: Show the solution
  code_prompt_hide: Hide the solution
jupyter:
  source_hidden: true
---
factors = [
    {"z": 1, "y": 2, "x": 2},
    {"z": 1, "y": 4, "x": 4},
    {"z": 2, "y": 8, "x": 8},
]
describe(nz.to_multiscales(stack, scale_factors=factors, chunks=32))

print("\nwithout scale factors:")
describe(nz.to_multiscales(stack, chunks=32))

# Each factor is relative to the original, not to the level before. Two
# levels shrink y and x only, until the pixels are as wide as the planes are
# apart. From there on, every axis halves.
#
# Left to itself, nz.to_multiscales reads the scale and starts the same way: it
# leaves the coarse axis alone until the others have caught up. Its last level
# differs. It does not shrink an axis below one chunk, and 20 planes would be
# less than a chunk of 32, so z stays as it is.
```

### 2. Chunk size against the number of files

Write `stack`, with one coarser level, in chunks of 32, 64 and 128 voxels.
Chart the number of files of each store. Then chart what a viewer has to
decode to show a small patch of one plane, `level.data[20, 100:140, 100:140]`.
Which chunk size would you choose?

```{code-cell} python
---
tags: [hide-cell]
mystnb:
  code_prompt_show: Show the solution
  code_prompt_hide: Hide the solution
jupyter:
  source_hidden: true
---
chunk_sizes = (32, 64, 128)
files, decoded = [], []
for chunks in chunk_sizes:
    pyramid = nz.to_multiscales(stack, scale_factors=[2], chunks=chunks)
    store = work / f"stack_{chunks}.ome.zarr"
    nz.to_ome_zarr(store, pyramid)
    files.append(sum(1 for path in store.rglob("*") if path.is_file()))
    level = pyramid.images[0]
    patch = level.data[20, 100:140, 100:140]
    # The stack has one byte per voxel, and a chunk is decoded whole.
    decoded.append(patch.npartitions * np.prod(level.data.chunksize) / 1000)

fig, axes = plt.subplots(1, 2, figsize=(8, 2.8), layout="constrained")
charts = {
    "Files in the store": files,
    "Kilobytes decoded for a patch of 40 × 40 pixels": decoded,
}
names = [str(chunks) for chunks in chunk_sizes]
for ax, (title, values) in zip(axes, charts.items()):
    bars = ax.bar(names, values, width=0.6, color="#257de0")
    ax.bar_label(bars, fmt="{:,.0f}", padding=3)
    ax.set_ylim(0, max(values) * 1.15)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.set_yticks([])
    ax.set_xlabel("chunk size (voxels)")
    ax.set_title(title, fontsize=10)
plt.show()

# Small chunks make small reads and many files. Large chunks make few files,
# and a viewer that wants 1,600 pixels decodes the whole stack. 128 is the
# default for a 3D image, and here it is too large: this stack is only 40
# planes of 256 pixels, and 32 or 64 serves a viewer better. Choose the chunks
# for the size of the image, and shards when small chunks make too many files:
# chunks of 32 for reading, packed into a few files for storing.
```

## What you learned

- `nz.to_ngff_image` says what an array means: axes, voxel size, position,
  units.
- `nz.to_multiscales` makes the pyramid and keeps its geometry right: the scale
  and the translation of every level follow from the scale factors.
- The method matters. Skipping pixels aliases, Gaussian smoothing is the
  default for intensities, and labels need a label method.
- Voxels that are not cubes take scale factors per axis.
- `nz.to_ome_zarr` writes the version and layout you choose. Read the store
  back, with validation, before you share it.
