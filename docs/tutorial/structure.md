---
file_format: mystnb
kernelspec:
  name: python
  display_name: Python (Pyodide)
  language: python
---
<!-- SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC -->
<!-- SPDX-License-Identifier: MIT -->

# 🧱 The structure of an OME-Zarr

+++ {"tags": ["jupyterlite_sphinx_strip"]}

```{notebooklite} structure.md
:new_tab: True
:new_tab_button_text: Run this lesson in your browser
```

:::{note}
The button opens this page as a Jupyter notebook that runs in your browser, on
[Pyodide](../pyodide.md). Nothing is installed on your computer and no server
runs the code. [The tutorial's front page](index.md#run-a-lesson) says what a
browser needs and how to run the lesson locally instead.
:::

+++

An OME-Zarr image is a tree of small JSON documents and compressed blocks of
pixels. Nothing in it is hidden: you can list it, open the documents in a text
editor and decode a block by hand. This lesson writes a small image and takes
it apart.

**Learning objectives.** After this lesson you can:

- name the parts of an OME-Zarr image: groups, arrays, chunks and the metadata
  that ties them together,
- read the `multiscales` metadata: axes, datasets and coordinate
  transformations,
- tell OME-Zarr 0.5 on Zarr v3 from OME-Zarr 0.4 on Zarr v2 by the files on
  disk,
- validate a store against the specification.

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
```

## An image to take apart

The image is a stack of 32 planes of 128 by 128 pixels with eighty blurry
spheres in it, a stand-in for fluorescent nuclei under a microscope. A plane is
2 µm from the next one and a pixel is 0.5 µm wide, as is common for a confocal
stack: the sampling along `z` is four times coarser than in the plane.

```{code-cell} python
rng = np.random.default_rng(seed=0)
shape = (32, 128, 128)
z, y, x = np.meshgrid(*(np.arange(n) for n in shape), indexing="ij", sparse=True)

spheres = np.zeros(shape)
for cz, cy, cx in rng.uniform(0, shape, size=(80, 3)):
    # A plane is four pixel widths from the next: scale z to keep them round.
    spheres += np.exp(-((4 * (z - cz)) ** 2 + (y - cy) ** 2 + (x - cx) ** 2) / 50)
volume = rng.poisson(100 + 2000 * np.minimum(spheres, 1)).astype(np.uint16)
volume.shape, volume.dtype
```

Three calls turn the array into an OME-Zarr image. `nz.to_ngff_image` attaches
what the pixels mean: the names of the dimensions, the size of a pixel and the
unit. `nz.to_multiscales` adds two smaller copies, one at half and one at a
quarter of the resolution. `nz.to_ome_zarr` writes all of it to a directory.
The last lesson of this tutorial is about these three calls; here they only
provide something to look at.

```{code-cell} python
image = nz.to_ngff_image(
    volume,
    dims=("z", "y", "x"),
    scale={"z": 2.0, "y": 0.5, "x": 0.5},
    translation={"z": 0.0, "y": 0.0, "x": 0.0},
    axes_units={"z": "micrometer", "y": "micrometer", "x": "micrometer"},
    name="nuclei",
)
multiscales = nz.to_multiscales(image, scale_factors=[2, 4], chunks=32)

scratch = tempfile.TemporaryDirectory()
work = Path(scratch.name)
store = work / "nuclei.ome.zarr"
nz.to_ome_zarr(store, multiscales)
```

`work` is a scratch directory. Python deletes it when `scratch` is replaced,
as when this cell runs again, or when the kernel stops. In a browser it lives
in memory.

## What is on disk

```{code-cell} python
files = [path for path in sorted(store.rglob("*")) if path.is_file()]
for path in files:
    print(f"{path.stat().st_size:>7,}  {path.relative_to(store)}")
assert len(files) == 28
assert sum(path.name == "zarr.json" for path in files) == 7
```

Twenty-eight files of two kinds:

- `zarr.json` files, seven of them. Each describes one *node* of the tree. A
  node is either a *group*, which holds other nodes, or an *array*, which holds
  pixels.
- Files under a `c` directory, twenty-one of them. Each is one *chunk*: a block
  of an array, compressed.

The tree has the root group `nuclei.ome.zarr`, a group for each resolution
level (`scale0`, `scale1`, `scale2`), and in each of those the array `nuclei`.

## The group document

The root `zarr.json` is where a reader starts.

```{code-cell} python
root = json.loads((store / "zarr.json").read_text())
print(list(root))
print(root["zarr_format"], root["node_type"])
```

The first two keys are Zarr's own: this is a group of a Zarr v3 hierarchy.
Zarr leaves `attributes` to its users, and OME-Zarr puts everything it has to
say under the `ome` key there.

```{code-cell} python
ome = root["attributes"]["ome"]
print("OME-Zarr version:", ome["version"])
assert ome["version"] == "0.5"

multiscale = ome["multiscales"][0]
print(json.dumps(multiscale["axes"], indent=2))
```

`axes` names the dimensions of the arrays in their order, with a type (`space`,
`time` or `channel`) and a unit. `datasets` lists the resolution levels, finest
first:

```{code-cell} python
for dataset in multiscale["datasets"]:
    print(dataset["path"])
    for transformation in dataset["coordinateTransformations"]:
        print("   ", transformation)
```

Each dataset has the path of its array and the *coordinate transformations*
that place the array in physical space. Along each axis,

    position = scale × index + translation

so pixel `(z, y, x) = (3, 10, 20)` of `scale0` is centred at
`(6.0, 5.0, 10.0)` micrometers.

`scale1` and `scale2` have a translation that is not 0, even though the image
was written with a translation of 0. The next section explains why.

The last key of the root document, `consolidated_metadata`, repeats the
`zarr.json` of every node below it:

```{code-cell} python
list(root["consolidated_metadata"]["metadata"])
```

It is a copy for speed. A reader that finds it has the whole tree after one
read, which matters when every read is a request to a server.

## Why is the translation not 0?

The image was written with a translation of 0, and `scale0` still has it.
`scale1` and `scale2` have a translation of 0.25 µm and 0.75 µm along `y` and
`x`, even though the image has not moved. This comes from what the translation
measures.

The translation is the position of the centre of the first pixel, not of its
corner. A pixel of `scale0` is 0.5 µm wide, so its centre is at 0 and its left
edge is at −0.25 µm. This is also why the axes of the figures in this lesson
start just below 0.

A pixel of `scale1` covers two pixels of `scale0`. It is 1 µm wide, and its
centre is halfway between the centres of the two pixels it covers, at 0.25 µm.
A pixel of `scale2` covers two pixels of `scale1`, is 2 µm wide, and has its
centre at 0.75 µm. Along `z`, where the planes of `scale0` are 2 µm apart, the
same rule gives 1 µm and 3 µm. In general, when a level is downsampled by a
factor `f`, the centre of its first pixel moves by (f − 1)/2 pixels of the
level before it:

    translation = previous translation + (f − 1) / 2 × previous scale

The left edge stays at −0.25 µm on every level, so all levels cover the same
area:

```{code-cell} python
def edges(level, dim):
    """The outer edges of a level's pixels along dim, in µm."""
    first = level.translation[dim] - level.scale[dim] / 2
    size = level.data.shape[level.dims.index(dim)]
    return first, first + size * level.scale[dim]


for number, level in enumerate(multiscales.images):
    left, right = edges(level, "x")
    print(
        f"scale{number}: pixel size {level.scale['x']:g} µm, "
        f"translation {level.translation['x']:g} µm, "
        f"edges {left:g} to {right:g} µm"
    )

assert [level.translation["x"] for level in multiscales.images] == [0, 0.25, 0.75]
for level in multiscales.images:
    for dim in level.dims:
        assert edges(level, dim) == edges(multiscales.images[0], dim)
```

The figure shows the first 4 µm of each level along `x`. The dots are the pixel
centres, and the orange line is the left edge of the image.

```{code-cell} python
fig, ax = plt.subplots(figsize=(7, 2.1), layout="constrained")
for row, level in enumerate(multiscales.images):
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
ax.axvline(edges(multiscales.images[0], "x")[0], color="#f47230", linewidth=1)
ax.set_yticks(range(3), ["scale0", "scale1", "scale2"])
ax.invert_yaxis()
ax.set_xlim(-0.5, 6.2)
ax.set_xticks(np.arange(0, 4.5, 0.5))
ax.spines[["top", "right", "left"]].set_visible(False)
ax.tick_params(left=False)
ax.set_xlabel("x (µm)")
ax.set_title("The first pixels of three levels and their centres", fontsize=10)
plt.show()
```

A viewer can switch between these levels and the image stays in place. If
every level had a translation of 0 instead, each coarser level would be shifted
a little, and the image would jump when the viewer switches level. This is a
common mistake in hand-written metadata, so it is worth checking the
translations when you write a pyramid yourself.

## The array document

```{code-cell} python
array = json.loads((store / "scale0" / "nuclei" / "zarr.json").read_text())
for key in ("shape", "data_type", "chunk_grid", "chunk_key_encoding", "codecs"):
    print(f"{key}: {array[key]}")
assert array["chunk_grid"]["configuration"]["chunk_shape"] == [32, 32, 32]
assert [codec["name"] for codec in array["codecs"]] == ["bytes", "zstd"]
```

- `shape` and `data_type`: 32 by 128 by 128 unsigned 16-bit integers.
- `chunk_grid`: the array is cut into blocks of 32 by 32 by 32, so one chunk
  along `z` and four along `y` and `x`: the sixteen files of `scale0`.
- `chunk_key_encoding`: the chunk with index `(0, 1, 2)` in that grid is stored
  under the key `c/0/1/2`.
- `codecs`: how a chunk becomes bytes. Here the values are written as
  little-endian bytes and then compressed with Zstandard.

## A chunk

That is all it takes to read a chunk without any Zarr library: read the file,
undo the compression, and interpret the bytes.

```{code-cell} python
import numcodecs

stored = (store / "scale0" / "nuclei" / "c" / "0" / "1" / "2").read_bytes()
block = np.frombuffer(numcodecs.Zstd().decode(stored), dtype="<u2")
block = block.reshape(32, 32, 32)

print(f"{len(stored):,} bytes in the file, {block.nbytes:,} bytes of pixels")
same = np.array_equal(block, volume[0:32, 32:64, 64:96])
print("the same as the array:", same)
assert same
```

Chunks are why Zarr scales. A reader fetches only the chunks its request
touches, several at once, and a writer can fill different chunks from
different processes without any of them waiting for another.

## Reading it back

`nz.from_ome_zarr` gives back what `nz.to_multiscales` made: a list of images,
one per level, each with its array, its `scale` and its `translation`.

```{code-cell} python
nuclei = nz.from_ome_zarr(store)
for level in nuclei.images:
    print(level.data.shape, level.scale, level.translation)
```

The arrays are [Dask arrays](https://docs.dask.org/en/stable/array.html):
nothing is read until pixels are asked for.

With the scale and the translation, the three levels can be drawn over the
same piece of physical space. `extent` returns the outer edges of the pixels of
a plane, which is what matplotlib's `imshow` wants to know.

```{code-cell} python
def extent(level):
    """The left, right, bottom and top edge of a level's y-x plane."""
    return (*edges(level, "x"), *reversed(edges(level, "y")))


fig, axes = plt.subplots(
    1, 3, figsize=(9.5, 3.6), sharex=True, sharey=True, layout="constrained"
)
for ax, level, dataset in zip(axes, nuclei.images, nuclei.metadata.datasets):
    # The plane nearest to z = 32 µm, whatever the level's sampling.
    index = round((32.0 - level.translation["z"]) / level.scale["z"])
    plane = np.asarray(level.data[index])
    ax.imshow(plane, cmap="gray", vmin=0, vmax=2200, extent=extent(level))
    rows, columns = plane.shape
    ax.set_title(f"{dataset.path}: {columns} × {rows} pixels", fontsize=10)
    ax.set_xlabel("x (µm)")
axes[0].set_ylabel("y (µm)")
plt.show()
```

The chunk grid can be drawn the same way. Every tile below is one file of
`scale0`.

```{code-cell} python
finest = nuclei.images[0]
left, right, bottom, top = extent(finest)
tile = finest.data.chunksize[-1] * finest.scale["x"]

fig, ax = plt.subplots(figsize=(4.6, 4.8), layout="constrained")
ax.imshow(
    np.asarray(finest.data[16]), cmap="gray", vmin=0, vmax=2200, extent=extent(finest)
)
for row in range(4):
    for column in range(4):
        ax.text(
            left + (column + 0.5) * tile,
            top + (row + 0.5) * tile,
            f"c/0/{row}/{column}",
            color="white",
            fontsize=8,
            ha="center",
            va="center",
        )
for edge in range(1, 4):
    ax.axvline(left + edge * tile, color="#f47230", linewidth=1)
    ax.axhline(top + edge * tile, color="#f47230", linewidth=1)
ax.set(xlabel="x (µm)", ylabel="y (µm)")
ax.set_title("The chunks of scale0 that hold plane 16", fontsize=10)
plt.show()
```

## The same image as OME-Zarr 0.4

`nz.to_ome_zarr` writes OME-Zarr 0.5 unless told otherwise. Most of the data
published before 2025 is OME-Zarr 0.4, which is stored in Zarr v2.

```{code-cell} python
store_v04 = work / "nuclei_v04.ome.zarr"
nz.to_ome_zarr(store_v04, multiscales, version="0.4")

for path in sorted(store_v04.rglob("*")):
    relative = path.relative_to(store_v04)
    if path.is_file() and relative.parts[0] not in ("scale1", "scale2"):
        print(f"{path.stat().st_size:>7,}  {relative}")
```

The tree is the same, and so are the chunks. What differs is where the
metadata lives:

| | OME-Zarr 0.4, Zarr v2 | OME-Zarr 0.5, Zarr v3 |
|---|---|---|
| A group | `.zgroup` and `.zattrs` | `zarr.json` with `node_type: group` |
| An array | `.zarray` and `.zattrs` | `zarr.json` with `node_type: array` |
| The OME-Zarr metadata | top level of `.zattrs` | `attributes.ome` of `zarr.json` |
| The OME-Zarr version | in each `multiscales` entry | `attributes.ome.version` |
| Compression | `compressor` and `filters` | `codecs` |
| Chunk `(0, 1, 2)` | `0/1/2` | `c/0/1/2` |
| Metadata in one read | `.zmetadata` | `consolidated_metadata` |

```{code-cell} python
attributes = json.loads((store_v04 / ".zattrs").read_text())
print("keys of .zattrs:", list(attributes))
print("version:", attributes["multiscales"][0]["version"])
print((store_v04 / "scale0" / "nuclei" / ".zarray").read_text())
```

For a reader of the image, none of this shows. `nz.from_ome_zarr` finds out
which version it has in front of it and returns the same model:

```{code-cell} python
nuclei_v04 = nz.from_ome_zarr(store_v04)
for new, old in zip(nuclei.images, nuclei_v04.images, strict=True):
    same_pixels = np.array_equal(new.data.compute(), old.data.compute())
    checks = (same_pixels, new.scale == old.scale, new.translation == old.translation)
    print(*checks)
    assert all(checks)
```

## A real image

Here is the metadata of a whole mouse brain imaged with a light-sheet
microscope at the Allen Institute for Neural Dynamics. It is OME-Zarr 0.4 in a
public bucket on Amazon S3. Opening it reads a few kilobytes of JSON.

```{code-cell} python
url = (
    "https://s3.us-west-2.amazonaws.com/aind-open-data/"
    "SmartSPIM_631680_2022-09-09_13-52-33_stitched_2022-11-10_17-18-18/"
    "processed/OMEZarr/Ex_647_Em_690.zarr"
)
brain = nz.from_ome_zarr(url)

for axis in brain.metadata.axes:
    print(axis.name, axis.type, axis.unit)
```

Five axes this time: one time point and one channel in front of the three
spatial axes. OME-Zarr allows two to five axes, always in the order time,
channel, space.

```{code-cell} python
for dataset, level in zip(brain.metadata.datasets, brain.images):
    scale = [level.scale[dim] for dim in ("z", "y", "x")]
    print(
        f"{dataset.path}  {level.data.shape}  {scale} µm"
        f"  {level.data.nbytes / 1e9:,.2f} GB"
    )
```

The structure is the one you took apart above: a group with `multiscales`
metadata, five arrays, a scale for each. The finest level is 637 GB of pixels,
and that changes nothing about how the store is laid out.
[The lesson on reading](https://ngff-zarr.readthedocs.io/en/latest/tutorial/reading.html)
looks at the pixels.

## Exercises

### 1. Validate a store

The OME-Zarr specification comes with JSON schemas, and
`nz.from_ome_zarr(store, validate=True)` checks the metadata against them.

1. Read `store` with `validate=True`. Does it pass?
2. Make a broken copy: load the root `zarr.json`, delete the `name` of the first
   axis, and write the document back. (`shutil.copytree` copies a store.)
3. Read the copy with `validate=True`, then without. What do the two messages
   tell you, and which would you rather get?

```{code-cell} python
---
tags: [hide-cell]
mystnb:
  code_prompt_show: Show the solution
  code_prompt_hide: Hide the solution
jupyter:
  source_hidden: true
---
import shutil

nz.from_ome_zarr(store, validate=True)
print("the store is valid")

broken = work / "broken.ome.zarr"
shutil.copytree(store, broken, dirs_exist_ok=True)
document = json.loads((broken / "zarr.json").read_text())
del document["attributes"]["ome"]["multiscales"][0]["axes"][0]["name"]
(broken / "zarr.json").write_text(json.dumps(document))

try:
    nz.from_ome_zarr(broken, validate=True)
except nz.ValidationError as error:
    print(f"validate=True: {type(error).__name__}: {error}")
    assert [problem.code for problem in error.problems] == ["schema"]
else:
    raise AssertionError("validate=True read an axis without a name")

try:
    nz.from_ome_zarr(broken, validate=False)
except ValueError as error:
    print(f"validate=False: {type(error).__name__}: {error}")
    assert "missing required field 'name'" in str(error)
else:
    raise AssertionError("validate=False read an axis without a name")

# With validate=True the message names the schema and the place in the document
# that breaks it ($.ome.multiscales[0].axes[0]) before anything else is done.
# Without it the reader fails when it trips over the missing field, and a
# mistake it does not trip over goes unnoticed.
```

+++ {"tags": ["jupyterlite_sphinx_strip"]}

:::{tip}
For a store on the web there is also the
[OME-NGFF validator](https://ome.github.io/ome-ngff-validator/), which runs in
the browser. Give it the address of a store with `?source=`:
[the mouse brain of this lesson](https://ome.github.io/ome-ngff-validator/?source=https://s3.us-west-2.amazonaws.com/aind-open-data/SmartSPIM_631680_2022-09-09_13-52-33_stitched_2022-11-10_17-18-18/processed/OMEZarr/Ex_647_Em_690.zarr).
:::

+++

### 2. What compression buys

`nz.to_ome_zarr` passes `compressors=` on to the arrays of a Zarr v3 store. It
takes a codec as it appears in `zarr.json`, for example
`{"name": "zstd", "configuration": {"level": 3}}`, and an empty list for no
compression. Write the image four times: with no compression, with `zstd`, and
with `blosc` around the `lz4` and the `zstd` compressor. Chart the size of the
chunks on disk. Which codec does `nz.to_ome_zarr` use when you do not say?

(`gzip`, common in older stores, is left out: ngff-zarr reads it everywhere
but does not write it in a browser.)

```{code-cell} python
---
tags: [hide-cell]
mystnb:
  code_prompt_show: Show the solution
  code_prompt_hide: Hide the solution
jupyter:
  source_hidden: true
---
def blosc(compressor):
    configuration = {"cname": compressor, "clevel": 3, "shuffle": "shuffle"}
    return {"name": "blosc", "configuration": configuration}


codecs = {
    "none": [],
    "zstd": {"name": "zstd", "configuration": {"level": 3}},
    "blosc, lz4": blosc("lz4"),
    "blosc, zstd": blosc("zstd"),
}
megabytes = {}
for number, (name, codec) in enumerate(codecs.items()):
    target = work / f"nuclei_codec{number}.ome.zarr"
    nz.to_ome_zarr(target, multiscales, compressors=codec)
    chunks = [path for path in target.rglob("c/*/*/*") if path.is_file()]
    megabytes[name] = sum(path.stat().st_size for path in chunks) / 1e6

fig, ax = plt.subplots(figsize=(5.5, 2.6), layout="constrained")
bars = ax.barh(list(megabytes), list(megabytes.values()), height=0.6, color="#257de0")
ax.bar_label(bars, fmt="{:.2f} MB", padding=4)
ax.invert_yaxis()
ax.spines[["top", "right"]].set_visible(False)
ax.set_xlim(0, 1.2 * max(megabytes.values()))
ax.set_xlabel("size of all chunks (MB)")
ax.set_title("The image on disk, by compression codec", fontsize=10)
plt.show()

# Without `compressors`, the array document above says: zstd.
# The pixels are 16-bit counts with noise, so no codec gets far below half the
# size. blosc shuffles the bytes first: it puts the high bytes of neighbouring
# pixels, which hardly change, next to each other, and that helps either
# compressor. lz4 is the faster of the two and zstd the smaller.
```

## What you learned

- An OME-Zarr image is a Zarr group with `multiscales` metadata and one array
  per resolution level. Each array is a set of compressed chunks.
- The metadata is JSON you can read: `axes` name and type the dimensions, and
  each dataset's `scale` and `translation` place its pixels in physical space.
- The translation is the position of the centre of the first pixel. It grows
  from level to level, but every level covers the same area.
- OME-Zarr 0.5 keeps its metadata in the `zarr.json` files of Zarr v3, and 0.4
  in the `.zattrs`, `.zgroup` and `.zarray` files of Zarr v2. ngff-zarr reads
  both into the same model and writes either.
- `validate=True` checks a store against the specification's schemas.
- An image of 637 GB has the same structure as one of 1 MB.
