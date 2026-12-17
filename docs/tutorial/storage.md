---
file_format: mystnb
kernelspec:
  name: python
  display_name: Python (Pyodide)
  language: python
---
<!-- SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC -->
<!-- SPDX-License-Identifier: MIT -->

# 🗄️ Storage backends

+++ {"tags": ["jupyterlite_sphinx_strip"]}

```{notebooklite} storage.md
:new_tab: True
:new_tab_button_text: Run this lesson in your browser
```

+++

The files of [the first lesson](https://ngff-zarr.readthedocs.io/en/latest/tutorial/structure.html)
were in a directory, but nothing about OME-Zarr needs a directory. Zarr reads
and writes through a *store*, and a store is anything that maps names to bytes.
This lesson puts one image into four of them.

**Learning objectives.** After this lesson you can:

- explain a Zarr store as a mapping from keys to bytes,
- read the same image from a Python `dict`, a directory, a single `.ozx` file
  and a web server,
- say what sharding changes on disk and what it leaves alone,
- choose a layout for a use case.

```{code-cell} python
:tags: [remove-cell]

import sys

if sys.platform == "emscripten":
    import warnings

    import piplite

    await piplite.install(["ngff-zarr", "matplotlib"])
    # itkwasm-downsample-emscripten calls a Pyodide method that is deprecated.
    warnings.filterwarnings("ignore", message="JsProxy.as_object_map")
```

```{code-cell} python
import json
import tempfile
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from ngff_zarr import from_ome_zarr, to_multiscales, to_ngff_image, to_ome_zarr
```

## An image in a directory

The image is a small stack of synthetic fluorescent beads, cut into chunks of
16 pixels on a side so that there are plenty of them: three resolution levels
with 128, 16 and 4 chunks.

```{code-cell} python
rng = np.random.default_rng(seed=1)
shape = (32, 128, 128)
z, y, x = np.meshgrid(*(np.arange(n) for n in shape), indexing="ij", sparse=True)

beads = np.zeros(shape)
for cz, cy, cx in rng.uniform(0, shape, size=(60, 3)):
    beads += np.exp(-((4 * (z - cz)) ** 2 + (y - cy) ** 2 + (x - cx) ** 2) / 30)
volume = rng.poisson(100 + 2000 * np.minimum(beads, 1)).astype(np.uint16)

image = to_ngff_image(
    volume,
    dims=("z", "y", "x"),
    scale={"z": 2.0, "y": 0.5, "x": 0.5},
    axes_units={"z": "micrometer", "y": "micrometer", "x": "micrometer"},
    name="beads",
)
multiscales = to_multiscales(image, scale_factors=[2, 4], chunks=16)

scratch = tempfile.TemporaryDirectory()
work = Path(scratch.name)
directory = work / "beads.ome.zarr"
to_ome_zarr(directory, multiscales)
```

## A store maps keys to bytes

Forget for a moment that these are files. Each has a name relative to the root
of the store, its *key*, and some bytes, its *value*. A Python `dict` can hold
that:

```{code-cell} python
mapping = {
    path.relative_to(directory).as_posix(): path.read_bytes()
    for path in sorted(directory.rglob("*"))
    if path.is_file()
}
keys = list(mapping)
print(len(mapping), "keys")
print(*keys[:3], "...", *keys[-3:], sep="\n")
assert len(mapping) == 155
```

There are two kinds of value. A `zarr.json` is a JSON document, and a key under
`c/` is a compressed chunk, here beginning with the four bytes that open every
Zstandard frame:

```{code-cell} python
print(mapping["scale0/beads/zarr.json"][:60])
print(mapping["scale0/beads/c/0/0/0"][:4].hex(" "))
```

The `dict` is a store. `from_ome_zarr` reads the image from it as it does from
the directory:

```{code-cell} python
from_dict = from_ome_zarr(mapping)
from_directory = from_ome_zarr(directory)

for a, b in zip(from_dict.images, from_directory.images, strict=True):
    same = np.array_equal(a.data.compute(), b.data.compute())
    print(a.data.shape, same)
    assert same
```

Zarr asks three things of a store: give me the bytes of this key (or a range of
them), keep these bytes under this key, and tell me which keys you have. A
directory can do that, and so can a ZIP file and an object store such as Amazon
S3. A plain web server can do the first of the three, which is enough for
reading.

Where the bytes of this image are:

```{code-cell} python
kinds = {"metadata": [], "scale0 chunks": [], "scale1 chunks": [], "scale2 chunks": []}
for key, value in mapping.items():
    kind = "metadata" if key.endswith("zarr.json") else f"{key.split('/')[0]} chunks"
    kinds[kind].append(len(value))
assert [len(sizes) for sizes in kinds.values()] == [7, 128, 16, 4]

fig, ax = plt.subplots(figsize=(6, 2.6), layout="constrained")
kilobytes = [sum(sizes) / 1e3 for sizes in kinds.values()]
bars = ax.barh(list(kinds), kilobytes, height=0.6, color="#257de0")
labels = [
    f"{kb:,.0f} kB in {len(sizes)} keys" for kb, sizes in zip(kilobytes, kinds.values())
]
ax.bar_label(bars, labels=labels, padding=4)
ax.invert_yaxis()
ax.spines[["top", "right"]].set_visible(False)
ax.set_xlim(0, 1.5 * max(kilobytes))
ax.set_xlabel("bytes stored (kB)")
ax.set_title("What the keys of the store hold", fontsize=10)
plt.show()
```

Nearly all of it is the finest level. Each level here has an eighth of the
pixels of the one before, so the whole pyramid costs about a seventh more than
the image alone.

## One file per chunk, or many chunks per file

The directory has one file per chunk: 148 chunk files for an image of 1 MB.
The mouse brain of the first lesson would have nearly two hundred thousand at
a sensible chunk size. That many small files are slow to copy, to list and to
delete, and some file systems and transfer tools give up on them.

Zarr v3 has an answer, *sharding*. A shard is one file that holds several
chunks and, at its end, an index of where each chunk starts. `chunks_per_shard`
turns it on:

```{code-cell} python
sharded = work / "beads_sharded.ome.zarr"
to_ome_zarr(sharded, multiscales, chunks_per_shard=4)

for path in sorted(sharded.rglob("*")):
    if path.is_file():
        print(f"{path.stat().st_size:>8,}  {path.relative_to(sharded)}")

shards = [
    sum(path.is_file() for path in (sharded / level).rglob("c/*/*/*"))
    for level in ("scale0", "scale1", "scale2")
]
assert shards == [4, 1, 1]
```

Four chunks per shard along each axis: the 2 by 8 by 8 chunks of `scale0` now
sit in four files, and each coarser level in one. The array document tells a
reader how:

```{code-cell} python
array = json.loads((sharded / "scale0" / "beads" / "zarr.json").read_text())
print("chunk_grid:", array["chunk_grid"]["configuration"])
codec = array["codecs"][0]
print("codec:", codec["name"])
print("  chunk_shape:", codec["configuration"]["chunk_shape"])
print("  codecs:", [inner["name"] for inner in codec["configuration"]["codecs"]])
assert array["chunk_grid"]["configuration"]["chunk_shape"] == [32, 64, 64]
assert codec["name"] == "sharding_indexed"
assert codec["configuration"]["chunk_shape"] == [16, 16, 16]
```

What Zarr calls a chunk is now the shard, 32 by 64 by 64, and the
`sharding_indexed` codec cuts it into the chunks of 16 by 16 by 16 that are
compressed one by one. A reader still fetches single chunks. It reads the
index of a shard and then only the byte ranges it needs:

```{code-cell} python
from_shards = from_ome_zarr(sharded)
print("chunks as read:", from_shards.images[0].data.chunksize)
same = np.array_equal(from_shards.images[0].data.compute(), volume)
print(same)
assert same
```

The price is paid when writing: a shard is written in one piece, so two
writers must never work on the same shard.

## One file for everything: `.ozx`

To send somebody an image, one file is better still. A path that ends in
`.ozx` makes `to_ome_zarr` write an *OME-Zarr zip file*: the whole store in a
ZIP archive, laid out so that it can be read in place.

```{code-cell} python
archive = work / "beads.ozx"
to_ome_zarr(archive, multiscales)

with zipfile.ZipFile(archive) as zip_file:
    print("comment:", zip_file.comment.decode())
    members = zip_file.infolist()
    for member in members[:9]:
        compressed = "compressed" if member.compress_type else "stored"
        print(f"{member.file_size:>8,}  {compressed}  {member.filename}")
    print(len(members), "members")
    scale0 = json.loads(zip_file.read("scale0/beads/zarr.json"))
```

A ZIP archive is a store too: the member names are the keys. Three things
make an `.ozx` file more than a zipped directory:

- The members are stored, not compressed again. The chunks are compressed
  already, and a stored member can be read with a byte-range request.
- The `zarr.json` documents come first, the root one before the others, so a
  reader finds the metadata at once. The archive's comment says so.
- The arrays are sharded (ngff-zarr uses two chunks per shard along each axis
  unless you say otherwise), which keeps the archive's own index small.

```{code-cell} python
documents = [member.filename.endswith("zarr.json") for member in members]
assert all(member.compress_type == zipfile.ZIP_STORED for member in members)
assert members[0].filename == "zarr.json"
assert documents == sorted(documents, reverse=True)
assert scale0["chunk_grid"]["configuration"]["chunk_shape"] == [32, 32, 32]

from_archive = from_ome_zarr(archive)
same = np.array_equal(from_archive.images[0].data.compute(), volume)
print(same)
assert same
```

The three layouts side by side:

```{code-cell} python
def files(path):
    return [path] if path.is_file() else [p for p in path.rglob("*") if p.is_file()]


layouts = {"directory": directory, "sharded directory": sharded, ".ozx file": archive}
counts = [len(files(path)) for path in layouts.values()]
megabytes = [
    sum(p.stat().st_size for p in files(path)) / 1e6 for path in layouts.values()
]

fig, (left, right) = plt.subplots(
    1, 2, figsize=(8, 2.4), sharey=True, layout="constrained"
)
for ax, values, fmt, label in (
    (left, counts, "{:.0f}", "files"),
    (right, megabytes, "{:.2f} MB", "size on disk (MB)"),
):
    bars = ax.barh(list(layouts), values, height=0.6, color="#257de0")
    ax.bar_label(bars, fmt=fmt, padding=4)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlim(0, 1.3 * max(values))
    ax.set_xlabel(label)
left.invert_yaxis()
fig.suptitle("One image in three layouts", fontsize=10)
plt.show()
```

The same pixels and the same compression, so the same size to within a few
kilobytes of indexes. Only the number of files changes.

## A store on the web

The keys of a store can also be the paths of a web address. The mouse brain of
the first lesson is in a public Amazon S3 bucket, and S3 serves every object
over HTTPS: the key `4/.zarray` of the store is at the store's address followed
by `/4/.zarray`.

```{code-cell} python
url = (
    "https://s3.us-west-2.amazonaws.com/aind-open-data/"
    "SmartSPIM_631680_2022-09-09_13-52-33_stitched_2022-11-10_17-18-18/"
    "processed/OMEZarr/Ex_647_Em_690.zarr"
)
brain = from_ome_zarr(url)
coarsest = brain.images[-1]
print(coarsest.data.shape, coarsest.data.chunksize)
```

The same function, and the same lazy arrays as from the `dict`. Reading a
corner of one plane requests the one chunk that holds it:

```{code-cell} python
np.asarray(coarsest.data[0, 0, 131, 300:304, 200:206])
```

On your own computer ngff-zarr also takes `s3://`, `gs://` and `azure://`
addresses, with credentials in `storage_options`, when it is installed with the
`remote` extra. In a browser only `http://` and `https://` addresses work, and
only if the server allows requests from other sites
([CORS](https://developer.mozilla.org/en-US/docs/Web/HTTP/Guides/CORS)), as
this bucket does. A page served over `https://`, like this one, can only read
`https://` addresses: the browser blocks a plain `http://` store as
[mixed content](https://developer.mozilla.org/en-US/docs/Web/Security/Mixed_content),
CORS or not.

## What ngff-zarr writes to

Reading works from any of these stores. Writing is narrower: `to_ome_zarr`
writes to a directory or to an `.ozx` file, and says so when given something
else:

```{code-cell} python
for target in ({}, "https://example.org/beads.ome.zarr"):
    try:
        to_ome_zarr(target, multiscales)
    except TypeError as error:
        print(str(error).split(". ")[0])
    else:
        raise AssertionError(f"to_ome_zarr wrote to {target!r}")
```

To publish an image, write it locally and copy the directory to the bucket or
the web server with the tool that belongs to it (`aws s3 sync`, `rclone`,
`rsync`). The store does not change by being copied: the paths become the keys.

## In a browser

The lesson runs unchanged on your computer and in a browser. Underneath, the
two differ:

| | On your computer | In a browser (Pyodide) |
|---|---|---|
| Zarr engine | zarrista, on the Rust `zarrs` library | zarrita, in JavaScript |
| A local path | the file system | a file system in memory, gone when the tab closes |
| Remote reads | `https://`, `s3://`, `gs://`, `azure://` | `https://` (`http://` only from an `http://` page), from servers that allow CORS |
| A remote `.ozx` | read in place with byte-range requests | download it first |
| Parallelism | threads | one thread, or a pool of web workers |

## Exercises

### 1. Count the files of a large image

The finest level of the mouse brain has 4200 by 10240 by 7400 voxels.
`brain.images` gives you the shape of every level.

1. How many chunk files would the five levels have with chunks of 128 voxels on
   a side?
2. And how many shard files with eight chunks per shard along each axis?
3. Why would you not want the first on a laptop or a shared file system?

```{code-cell} python
---
tags: [hide-cell]
mystnb:
  code_prompt_show: Show the solution
  code_prompt_hide: Hide the solution
jupyter:
  source_hidden: true
---
def pieces(shape, side):
    """How many blocks of `side` voxels it takes to cover an array."""
    return int(np.prod([-(-n // side) for n in shape]))


chunks = shards = 0
for level in brain.images:
    volume_shape = level.data.shape[2:]  # without the time and channel axes
    chunks += pieces(volume_shape, 128)
    shards += pieces(volume_shape, 8 * 128)
    print(volume_shape, pieces(volume_shape, 128), pieces(volume_shape, 8 * 128))
print(f"{chunks:,} chunk files, or {shards:,} shard files")

# 176,000 files of a megabyte or two each:
# - every file costs an entry in the file system's tables, and group quotas on
#   shared file systems count files as well as bytes,
# - listing, copying or deleting them takes one operation per file, so minutes
#   to hours where a few hundred large files take seconds,
# - sync tools and object stores charge time or money per file.
# 475 shards of up to a gigabyte hold the same chunks, each still readable on
# its own.
```

### 2. Choose a layout

You have two jobs:

1. A collaborator wants `multiscales` as one download.
2. A cluster job will compute the finest level of an image of this shape with
   eight workers. Worker *k* writes the pixels with `16 k ≤ y < 16 (k + 1)`:
   one row of chunks each.

Choose a layout for each and write the first. How many files does each have?
For the second, which values of `chunks_per_shard` are safe?

```{code-cell} python
---
tags: [hide-cell]
mystnb:
  code_prompt_show: Show the solution
  code_prompt_hide: Hide the solution
jupyter:
  source_hidden: true
---
# 1. One download: an .ozx file.
download = work / "for_a_collaborator.ozx"
to_ome_zarr(download, multiscales)
print("one download:", len(files(download)), "file")

# 2. Parallel writers must never share a file. With one file per chunk they
# cannot: that is the plain directory.
print("plain directory:", len(files(directory)), "files")

# A shard is written in one piece, so shards are safe only if no shard spans
# two workers. Along y, where the work is divided, a shard may hold one chunk;
# along z and x it may be as long as the array.
aligned = work / "beads_aligned.ome.zarr"
to_ome_zarr(aligned, multiscales, chunks_per_shard={"z": 2, "y": 1, "x": 8})
print("shards along z and x only:", len(files(aligned)), "files")
```

## What you learned

- A Zarr store maps keys to bytes. A `dict`, a directory, a ZIP archive and a
  bucket behind a web address are all stores, and `from_ome_zarr` reads an
  image from each with the same call.
- A directory keeps one file per chunk. Sharding packs many chunks into one
  file that is still read chunk by chunk.
- An `.ozx` file is a whole store in one ZIP archive that can be read without
  unpacking.
- ngff-zarr writes to directories and `.ozx` files. A remote store is a local
  one, copied.
