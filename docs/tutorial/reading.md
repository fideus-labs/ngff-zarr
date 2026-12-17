---
file_format: mystnb
kernelspec:
  name: python
  display_name: Python (Pyodide)
  language: python
---
<!-- SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC -->
<!-- SPDX-License-Identifier: MIT -->

# 🔎 Reading OME-Zarr data

+++ {"tags": ["jupyterlite_sphinx_strip"]}

```{notebooklite} reading.md
:new_tab: True
:new_tab_button_text: Run this lesson in your browser
```

+++

The image of this lesson is 637 GB: a whole mouse brain, imaged with a
light-sheet microscope at the Allen Institute for Neural Dynamics and published
as OME-Zarr in a public Amazon S3 bucket. You will open it in a few seconds
and look at it without downloading more than a few megabytes, because an
OME-Zarr image is stored in chunks and at several resolutions.

**Learning objectives.** After this lesson you can:

- open a multiscale image that is far larger than memory and inspect it,
- pick the resolution level that suits a task,
- convert between physical positions and array indices with `scale` and
  `translation`,
- predict how many chunks a request reads.

```{code-cell} python
:tags: [remove-cell]

import sys

if sys.platform == "emscripten":
    import piplite

    await piplite.install(["ngff-zarr", "matplotlib"])
```

```{code-cell} python
import matplotlib.pyplot as plt
import numpy as np
from ngff_zarr import from_ome_zarr
```

## Open the image

```{code-cell} python
url = (
    "https://s3.us-west-2.amazonaws.com/aind-open-data/"
    "SmartSPIM_631680_2022-09-09_13-52-33_stitched_2022-11-10_17-18-18/"
    "processed/OMEZarr/Ex_647_Em_690.zarr"
)
brain = from_ome_zarr(url)
print(len(brain.images), "resolution levels")
```

`from_ome_zarr` has read the metadata of the store and of its five arrays, a
few kilobytes of JSON, and no pixel. `brain.images` has one image per
resolution level, finest first. Each knows its dimensions, the size of a voxel
and where its first voxel is:

```{code-cell} python
finest = brain.images[0]
print(finest.dims)
print(finest.scale)
print(finest.translation)
print(finest.axes_units)
```

The array has five dimensions. The first two, time and channel, have length
one here. A voxel is 2 µm along `z` and 1.8 µm along `y` and `x`.

```{code-cell} python
def readable(nbytes):
    """A number of bytes with a unit and three significant digits."""
    for unit in ("bytes", "kB", "MB"):
        if nbytes < 1000:
            return f"{nbytes:.3g} {unit}"
        nbytes /= 1000
    return f"{nbytes:.3g} GB"


for number, level in enumerate(brain.images):
    voxel = " × ".join(f"{level.scale[dim]:g}" for dim in ("z", "y", "x"))
    print(
        f"level {number}: {level.data.shape}  {voxel} µm  {readable(level.data.nbytes)}"
    )
```

Each level has half the resolution of the one before along every axis, so an
eighth of its voxels. The sizes span more than three orders of magnitude:

```{code-cell} python
sizes = [level.data.nbytes for level in brain.images]

fig, ax = plt.subplots(figsize=(5.5, 3), layout="constrained")
ax.plot(
    range(len(sizes)), sizes, color="#257de0", linewidth=2, marker="o", markersize=7
)
for number, size in enumerate(sizes):
    ax.annotate(
        readable(size), (number, size), xytext=(8, 6), textcoords="offset points"
    )
ax.set_yscale("log")
ax.set_xticks(range(len(sizes)))
ax.set_xlim(-0.3, len(sizes) - 0.3)
ax.set_ylim(sizes[-1] / 3, sizes[0] * 6)
ax.spines[["top", "right"]].set_visible(False)
ax.set(xlabel="resolution level", ylabel="size of the pixels (bytes)")
ax.set_title("Uncompressed size of each level of the mouse brain", fontsize=10)
plt.show()
```

The finest level does not fit in the memory of any workstation. The coarsest
fits in the memory of a phone.

## A lazy array

The pixels of a level are a [Dask array](https://docs.dask.org/en/stable/array.html):
a description of an array that is not in memory.

```{code-cell} python
coarsest = brain.images[-1]
assert coarsest.data.numblocks == (1, 1, 262, 1, 1)
coarsest.data
```

Dask's chunks are the chunks of the Zarr array: this level is stored as 262
chunks, one per `z` plane. Indexing a Dask array gives another lazy array, and
nothing is fetched until you ask for values, with `np.asarray` or `.compute()`.

## Read one plane

```{code-cell} python
plane = np.asarray(coarsest.data[0, 0, 100])
plane.shape, plane.dtype, int(plane.max())
```

The first two indices pick the only time point and the only channel, and the
third a plane. One request for one chunk of about 140 kB went to S3.

To draw the plane with physical axes, matplotlib needs to know where the outer
edges of the pixels are. `translation` is the position of the centre of the
first pixel, so the first edge is half a pixel before it.

```{code-cell} python
def edges(level, dim, start, stop):
    """The outer edges, in millimetres, of the pixels start to stop along dim."""
    first = level.translation[dim] + (start - 0.5) * level.scale[dim]
    last = level.translation[dim] + (stop - 0.5) * level.scale[dim]
    return first / 1000, last / 1000


def extent(level, rows, columns):
    """What imshow needs to place rows and columns of a level's y-x plane."""
    left_right = edges(level, "x", columns.start, columns.stop)
    top_bottom = edges(level, "y", rows.start, rows.stop)
    return (*left_right, *reversed(top_bottom))


rows, columns = slice(0, plane.shape[0]), slice(0, plane.shape[1])

brightest = np.percentile(plane, 99.8)

fig, ax = plt.subplots(figsize=(4.4, 5.6), layout="constrained")
picture = ax.imshow(
    plane, cmap="gray", vmin=0, vmax=brightest, extent=extent(coarsest, rows, columns)
)
fig.colorbar(picture, ax=ax, label="intensity", shrink=0.7)
ax.set(xlabel="x (mm)", ylabel="y (mm)")
ax.set_title("A horizontal section, 3.2 mm into the brain, at level 4", fontsize=10)
plt.show()
```

## From positions to indices

The scale and the translation of a level tie its indices to physical space:

    position = scale × index + translation

and the other way round, `index = (position − translation) / scale`, rounded to
the nearest whole number. The same position has a different index at every
level:

```{code-cell} python
def index_of(level, dim, position):
    """The index along dim of the pixel nearest to a position in micrometers."""
    return round((position - level.translation[dim]) / level.scale[dim])


position = {"z": 3200.0, "y": 6000.0, "x": 5500.0}
for number, level in enumerate(brain.images):
    indices = [index_of(level, dim, position[dim]) for dim in ("z", "y", "x")]
    print(f"level {number}: {indices}")
```

Working in physical units is what lets you move between levels. Here is the
same piece of the brain, 3 mm on a side around that position, read from three
levels:

```{code-cell} python
half = 1500.0

fig, axes = plt.subplots(1, 3, figsize=(10, 3.9), layout="constrained")
for ax, number in zip(axes, (4, 3, 2)):
    level = brain.images[number]
    plane_index = index_of(level, "z", position["z"])
    rows = slice(
        index_of(level, "y", position["y"] - half),
        index_of(level, "y", position["y"] + half),
    )
    columns = slice(
        index_of(level, "x", position["x"] - half),
        index_of(level, "x", position["x"] + half),
    )
    region = np.asarray(level.data[0, 0, plane_index, rows, columns])
    ax.imshow(
        region, cmap="gray", vmin=0, vmax=brightest, extent=extent(level, rows, columns)
    )
    ax.set_title(
        f"level {number}: {region.shape[1]} × {region.shape[0]} pixels"
        f" of {level.scale['x']:g} µm",
        fontsize=10,
    )
    ax.set_xlabel("x (mm)")
axes[0].set_ylabel("y (mm)")
plt.show()
```

The right level is the coarsest one that still shows what you need. A figure
that is 300 pixels wide on screen gains nothing from a level with more pixels
than that across the region, and a measurement of a structure 100 µm across
does not need voxels of 2 µm.

## How many chunks does a request read?

A Zarr reader cannot fetch part of a chunk. It fetches every chunk that the
request touches, whole, and decompresses it. The chunk shape therefore decides
which requests are cheap.

```{code-cell} python
level = brain.images[2]
print("shape: ", level.data.shape)
print("chunks:", level.data.chunksize)
```

In this store a chunk is a whole `z` plane. `npartitions` counts the chunks of
a Dask array, and for a slice of one, the chunks the slice touches:

```{code-cell} python
plane_bytes = level.data[0, 0, 0].nbytes
requests = {
    "one plane": level.data[0, 0, 400],
    "100 × 100 pixels of one plane": level.data[0, 0, 400, 1000:1100, 800:900],
    "100 planes of 100 × 100 pixels": level.data[0, 0, 400:500, 1000:1100, 800:900],
    "one line along z": level.data[0, 0, :, 1000, 800],
}
for name, request in requests.items():
    read = request.npartitions * plane_bytes
    print(
        f"{name}: {request.size:,} pixels"
        f" from {request.npartitions:,} chunks, {readable(read)}"
    )
```

A small square of one plane costs as much as the whole plane, and a line of
1050 pixels along `z` would decompress all 10 GB of the level. This layout is
made for looking at planes, one after another, which is how a light-sheet
microscope records and how a slice viewer reads. An image meant to be explored
in three dimensions is better cut into small cubes, as the one in
[the lesson on visualization](https://ngff-zarr.readthedocs.io/en/latest/tutorial/visualization.html)
is. Before a large read, look at `chunksize`.

## Exercises

### 1. What the pyramid costs

How large are the four coarser levels together, as a fraction of the finest
level? Why does the number come out so close to one seventh?

```{code-cell} python
---
tags: [hide-cell]
mystnb:
  code_prompt_show: Show the solution
  code_prompt_hide: Hide the solution
jupyter:
  source_hidden: true
---
fraction = sum(sizes[1:]) / sizes[0]
print(f"{fraction:.4f}, and 1/7 = {1 / 7:.4f}")
assert abs(fraction - 1 / 7) < 0.001

# Each level has 1/8 of the voxels of the one before, so the coarser levels
# add 1/8 + 1/64 + 1/512 + ... of the finest level. That series sums to 1/7.
# For a 2D image, where each level has 1/4 of the pixels, it sums to 1/3.
```

### 2. A section across the planes

Read a section perpendicular to the planes from the coarsest level: every
eighth plane, at row 320, with `coarsest.data[0, 0, ::8, 320, :]`.

1. How many chunks does the read fetch? How many would it be without the step?
2. Draw the section with physical axes and the right proportions. What is the
   distance between two of its rows?

```{code-cell} python
---
tags: [hide-cell]
mystnb:
  code_prompt_show: Show the solution
  code_prompt_hide: Hide the solution
jupyter:
  source_hidden: true
---
step = 8
request = coarsest.data[0, 0, ::step, 320, :]
print(request.npartitions, "chunks, not", coarsest.data[0, 0, :, 320, :].npartitions)
section = np.asarray(request)

# A row of the section is one plane in eight: 8 × 32 µm = 0.256 mm apart.
spacing = step * coarsest.scale["z"]
first = coarsest.translation["z"] - spacing / 2
z_edges = (first / 1000, (first + section.shape[0] * spacing) / 1000)

fig, ax = plt.subplots(figsize=(6, 3.9), layout="constrained")
ax.imshow(
    section,
    cmap="gray",
    vmin=0,
    vmax=np.percentile(section, 99.8),
    extent=(*edges(coarsest, "x", 0, section.shape[1]), *reversed(z_edges)),
)
ax.set(xlabel="x (mm)", ylabel="z (mm)")
ax.set_title(
    f"Every eighth plane at y = {320 * coarsest.scale['y'] / 1000:.1f} mm", fontsize=10
)
plt.show()
```

## What you learned

- `from_ome_zarr` opens an image of any size by reading its metadata. The
  pixels are lazy Dask arrays, one per resolution level.
- `scale` and `translation` convert between indices and physical positions,
  which is how a position is found at another level.
- A read fetches whole chunks. The chunk shape decides which reads are cheap,
  and `npartitions` of a sliced array tells you before you read.
- Start at the coarsest level and go finer only where the task needs it.
