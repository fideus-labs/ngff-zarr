---
file_format: mystnb
kernelspec:
  name: python
  display_name: Python (Pyodide)
  language: python
---
<!-- SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC -->
<!-- SPDX-License-Identifier: MIT -->

# 🎨 Visualizing OME-Zarr with matplotlib

+++ {"tags": ["jupyterlite_sphinx_strip"]}

```{notebooklite} visualization.md
:new_tab: True
:new_tab_button_text: Run this lesson in your browser
```

+++

A figure of a multiscale image needs three decisions: which resolution level
to read, where the pixels are in physical space, and which intensities to map
to black and to white. The metadata of an OME-Zarr answers the first two, and
the pixels themselves the third. This lesson makes figures of a magnetic
resonance image of a human brainstem with matplotlib.

**Learning objectives.** After this lesson you can:

- choose the resolution level that fits a figure,
- draw slices with physical axes and the right proportions,
- set a display window from the intensities and make projections,
- read a region at a finer level and colour a channel from its metadata.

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
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from ngff_zarr import from_ome_zarr
```

## The image

The image is an *ex vivo* scan of a human brainstem from the
[DANDI Archive](https://dandiarchive.org/dandiset/000243), 3.6 GB at full
resolution, served from the archive's S3 bucket.

```{code-cell} python
url = "https://dandiarchive.s3.amazonaws.com/zarr/7723d02f-1f71-4553-a7b0-47bda1ae8b42"
mri = from_ome_zarr(url)

for number, level in enumerate(mri.images):
    voxel = level.scale["x"]
    megabytes = level.data.nbytes / 1e6
    print(f"level {number}: {level.data.shape}  {voxel:.2f} mm  {megabytes:,.1f} MB")
print(mri.images[0].dims, mri.images[0].axes_units)
```

Six levels of a three-dimensional image, in millimetres, from voxels of 50 µm
to voxels of 1.6 mm.

This store is OME-Zarr 0.6, the first version of the format in which an image
can sit in several named *coordinate systems*:

```{code-cell} python
print([system.name for system in mri.metadata.coordinateSystems])
for transformation in mri.metadata.coordinateTransformations:
    print(
        transformation.type, transformation.input.name, "→", transformation.output.name
    )
```

The `scale` and `translation` of each level lead into the first one,
`intrinsic`, which is the space this lesson draws in. The affine
transformation leads on to a second one, taken from the NIfTI file the image
was converted from. ngff-zarr reads OME-Zarr 0.1 to 0.6 into the same model,
so nothing below depends on the version.

## Choose the level that fits the figure

A panel of a figure is a few hundred pixels wide on a screen. Reading more
voxels than that across the image costs time and memory and changes nothing
you can see. So start from the figure:

```{code-cell} python
def level_for(multiscales, dim, pixels):
    """The coarsest level with at least `pixels` samples along dim."""
    for level in reversed(multiscales.images):
        if level.data.shape[level.dims.index(dim)] >= pixels:
            return level
    return multiscales.images[0]


overview = level_for(mri, "x", 200)
print(overview.data.shape, overview.scale)
assert overview is mri.images[3]
assert overview.data.shape[overview.dims.index("x")] == 225
```

Level 3 has 225 voxels along `x`, enough for panels of 200 pixels, and is 7 MB
where the finest level is 3.6 GB. It fits in memory with room to spare, so
read all of it once:

```{code-cell} python
volume = np.asarray(overview.data)
volume.shape, volume.dtype, int(volume.min()), int(volume.max())
```

## Slices with physical axes

`imshow` draws an array as a grid of square pixels numbered from zero. Its
`extent` argument says instead where the outer edges of the grid are, and with
that, matplotlib labels the axes in millimetres and gives the picture the
proportions of the object, whatever the shape of a voxel.

```{code-cell} python
def edges(level, dim):
    """The outer edges of a level's voxels along dim, in the level's unit."""
    first = level.translation[dim] - level.scale[dim] / 2
    return first, first + level.data.shape[level.dims.index(dim)] * level.scale[dim]


def extent(level, down, across):
    """What imshow needs for a plane with `down` along its rows."""
    return (*edges(level, across), *reversed(edges(level, down)))


middle = {dim: size // 2 for dim, size in zip(overview.dims, volume.shape)}
planes = {
    ("y", "x"): volume[middle["z"]],
    ("z", "x"): volume[:, middle["y"]],
    ("z", "y"): volume[:, :, middle["x"]],
}

fig, axes = plt.subplots(
    1, 3, figsize=(10, 3), width_ratios=[90, 90, 55], layout="constrained"
)
for ax, ((down, across), plane) in zip(axes, planes.items()):
    ax.imshow(plane, cmap="gray", extent=extent(overview, down, across))
    ax.set(xlabel=f"{across} (mm)", ylabel=f"{down} (mm)")
fig.suptitle("Three planes through the middle of the brainstem, level 3", fontsize=10)
plt.show()
```

The metadata of this store names its axes `z`, `y` and `x` and gives their
unit. It does not say which anatomical direction each one runs in, so neither
do the labels.

## A display window from the intensities

Without `vmin` and `vmax`, `imshow` maps the smallest value to black and the
largest to white. Whether that is a good window depends on the image. Look at
the values first:

```{code-cell} python
tissue = volume[volume > 3000]
low, high = np.percentile(tissue, (2, 99.5))

fig, ax = plt.subplots(figsize=(6, 2.8), layout="constrained")
ax.hist(volume.ravel(), bins=200, color="#257de0")
ax.axvspan(low, high, color="#f47230", alpha=0.18, linewidth=0)
ax.text((low + high) / 2, 0.5e6, "window", ha="center")
ax.set_yscale("log")
ax.spines[["top", "right"]].set_visible(False)
ax.set(xlabel="intensity", ylabel="voxels")
ax.set_title("Intensities of level 3", fontsize=10)
plt.show()

print(f"{tissue.size / volume.size:.0%} of the voxels are tissue")
print(f"window: {low:,.0f} to {high:,.0f}")
```

Three quarters of the voxels are background, near 1000. The tissue spreads
from 4000 to 30000. A window from percentiles of the tissue spends the grey
levels where the anatomy is, and it is a rule you can write down, unlike a pair
of numbers found by trying.

```{code-cell} python
plane = planes[("z", "x")]

fig, axes = plt.subplots(1, 2, figsize=(9, 2.7), layout="constrained")
windows = {
    "smallest to largest value": (volume.min(), volume.max()),
    "2nd to 99.5th percentile of the tissue": (low, high),
}
for ax, (title, (vmin, vmax)) in zip(axes, windows.items()):
    picture = ax.imshow(
        plane, cmap="gray", vmin=vmin, vmax=vmax, extent=extent(overview, "z", "x")
    )
    fig.colorbar(picture, ax=ax, label="intensity")
    ax.set(xlabel="x (mm)", ylabel="z (mm)")
    ax.set_title(title, fontsize=10)
plt.show()
```

The two differ little here, because this image has no outliers: its largest
value is tissue, and an `int16` voxel cannot be much brighter than that. In a
floating-point image, one voxel ten times brighter than the brightest tissue
would leave the tissue the darkest tenth of the grey levels and the left panel
nearly black. The percentiles would not notice it.

## Projections

A slice shows one plane. A projection collapses the volume along an axis: the
maximum keeps the brightest voxel on each line of sight, the mean averages
them.

```{code-cell} python
projections = {
    "maximum intensity projection": volume.max(axis=0),
    "mean intensity projection": volume.mean(axis=0),
}

fig, axes = plt.subplots(1, 2, figsize=(9, 3), layout="constrained")
for ax, (title, projection) in zip(axes, projections.items()):
    ax.imshow(projection, cmap="gray", extent=extent(overview, "y", "x"))
    ax.set(xlabel="x (mm)", ylabel="y (mm)")
    ax.set_title(f"{title} along z", fontsize=10)
plt.show()
```

The maximum brings out the bright surface and hides what lies beneath it. The
mean looks like a radiograph: thick parts are bright. Neither is a slice, and
a caption should say which one a figure shows.

## A closer look at a finer level

The overview is for finding things. For a detail, go back to the store and
read only the region, at a finer level. Positions in millimetres carry over
between levels:

```{code-cell} python
def index_of(level, dim, position):
    """The index along dim of the voxel nearest to a position."""
    return round((position - level.translation[dim]) / level.scale[dim])


def read_region(level, z, y, x):
    """One plane of a level: the voxels nearest z, between two y and two x."""
    rows = slice(index_of(level, "y", y[0]), index_of(level, "y", y[1]))
    columns = slice(index_of(level, "x", x[0]), index_of(level, "x", x[1]))
    region = np.asarray(level.data[index_of(level, "z", z), rows, columns])
    # The edges of the voxels that were read, for imshow.
    left = level.translation["x"] + (columns.start - 0.5) * level.scale["x"]
    top = level.translation["y"] + (rows.start - 0.5) * level.scale["y"]
    right = left + region.shape[1] * level.scale["x"]
    bottom = top + region.shape[0] * level.scale["y"]
    return region, (left, right, bottom, top)


z = sum(edges(overview, "z")) / 2
y, x = (20.0, 36.0), (20.0, 36.0)
detail, detail_extent = read_region(mri.images[1], z, y, x)
print(detail.shape, "voxels of", f"{mri.images[1].scale['x']:.1f} mm")
```

```{code-cell} python
fig, (left, right) = plt.subplots(
    1, 2, figsize=(9.5, 3.6), width_ratios=[1.6, 1], layout="constrained"
)
left.imshow(
    volume[index_of(overview, "z", z)],
    cmap="gray",
    vmin=low,
    vmax=high,
    extent=extent(overview, "y", "x"),
)
frame = Rectangle(
    (x[0], y[0]),
    x[1] - x[0],
    y[1] - y[0],
    fill=False,
    edgecolor="#f47230",
    linewidth=1.5,
)
left.add_patch(frame)
left.set_title("level 3, voxels of 0.4 mm", fontsize=10)
right.imshow(detail, cmap="gray", vmin=low, vmax=high, extent=detail_extent)
right.set_title("the framed region at level 1, voxels of 0.1 mm", fontsize=10)
for ax in (left, right):
    ax.set(xlabel="x (mm)", ylabel="y (mm)")
plt.show()
```

The detail is 160 by 160 voxels out of a level of 445 MB. The store keeps its
chunks as cubes of 64 voxels, so the read touched nine of them: under 5 MB of
voxels.

## Colour from the metadata

A fluorescence image has channels, and OME-Zarr can say how each should be
shown: its name, its colour and a display window, under the `omero` key. The
mouse brain of [the lesson on reading](https://ngff-zarr.readthedocs.io/en/latest/tutorial/reading.html)
has one channel:

```{code-cell} python
brain = from_ome_zarr(
    "https://s3.us-west-2.amazonaws.com/aind-open-data/"
    "SmartSPIM_631680_2022-09-09_13-52-33_stitched_2022-11-10_17-18-18/"
    "processed/OMEZarr/Ex_647_Em_690.zarr"
)
channel = brain.metadata.omero.channels[0]
print(channel.label, channel.color, channel.window)
```

The colour is magenta, `ff00ff`. A colormap from black to the channel's colour
shows the plane the way a microscope's software would. The window in this
store was never set (zero to one, for pixels that go up to a few hundred), so
it comes from the pixels again:

```{code-cell} python
coarsest = brain.images[-1]
section = np.asarray(coarsest.data[0, 0, 100])
colormap = LinearSegmentedColormap.from_list(
    channel.label, ["black", f"#{channel.color}"]
)

millimetres = [edge / 1000 for edge in extent(coarsest, "y", "x")]
fig, ax = plt.subplots(figsize=(4.4, 5.6), layout="constrained")
picture = ax.imshow(
    section,
    cmap=colormap,
    vmin=0,
    vmax=np.percentile(section, 99.8),
    extent=millimetres,
)
fig.colorbar(picture, ax=ax, label="intensity", shrink=0.7)
ax.set(xlabel="x (mm)", ylabel="y (mm)")
ax.set_title(f"Channel {channel.label}, level 4", fontsize=10)
plt.show()
```

+++ {"tags": ["jupyterlite_sphinx_strip"]}

:::{seealso}
matplotlib draws planes. To fly through a volume, use a viewer that streams
OME-Zarr: [neuroglancer](https://github.com/google/neuroglancer) and
[Vizarr](https://github.com/hms-dbmi/vizarr) run in a browser and
[napari](https://napari.org) on a desktop. The
[OME-NGFF validator](https://ome.github.io/ome-ngff-validator/) offers links
that open a store in several web viewers, for instance
[this lesson's brainstem](https://ome.github.io/ome-ngff-validator/?source=https://dandiarchive.s3.amazonaws.com/zarr/7723d02f-1f71-4553-a7b0-47bda1ae8b42).
They read the same chunks and the same levels as the code on this page.
:::

+++

## Exercises

### 1. One region, three levels and a scale bar

A figure in a paper has no axis ticks. It has a scale bar. Draw the framed
region of the brainstem at levels 3, 2 and 1 side by side, without axes, with
a bar of 5 mm in each panel. `read_region` does the reading.

```{code-cell} python
---
tags: [hide-cell]
mystnb:
  code_prompt_show: Show the solution
  code_prompt_hide: Hide the solution
jupyter:
  source_hidden: true
---
fig, axes = plt.subplots(1, 3, figsize=(9.5, 3.4), layout="constrained")
for ax, number in zip(axes, (3, 2, 1)):
    level = mri.images[number]
    region, region_extent = read_region(level, z, y, x)
    ax.imshow(region, cmap="gray", vmin=low, vmax=high, extent=region_extent)
    # The axes are in millimetres, so a bar of 5 mm is 5 units long.
    ax.plot([x[1] - 6.5, x[1] - 1.5], [y[1] - 1.5] * 2, color="white", linewidth=3)
    ax.text(x[1] - 4, y[1] - 2.2, "5 mm", color="white", ha="center")
    ax.set_axis_off()
    ax.set_title(f"level {number}: voxels of {level.scale['x']:.1f} mm", fontsize=10)
plt.show()
```

### 2. Another direction, another window

Project the volume along `x`, the long axis of the specimen, as a maximum and
as a mean. Then show the middle plane across `x` twice: with the window used
above, and with a window from the 50th to the 99.5th percentile of the tissue.
What does the narrower window show, and what does it lose?

```{code-cell} python
---
tags: [hide-cell]
mystnb:
  code_prompt_show: Show the solution
  code_prompt_hide: Hide the solution
jupyter:
  source_hidden: true
---
across_x = extent(overview, "z", "y")
narrow = np.percentile(tissue, (50, 99.5))
panels = {
    "maximum along x": (volume.max(axis=2), None),
    "mean along x": (volume.mean(axis=2), None),
    "middle plane, 2nd to 99.5th": (volume[:, :, middle["x"]], (low, high)),
    "middle plane, 50th to 99.5th": (volume[:, :, middle["x"]], narrow),
}

fig, axes = plt.subplots(1, 4, figsize=(10, 2.6), layout="constrained")
for ax, (title, (picture, window)) in zip(axes, panels.items()):
    vmin, vmax = window if window is not None else (None, None)
    ax.imshow(picture, cmap="gray", vmin=vmin, vmax=vmax, extent=across_x)
    ax.set_xlabel("y (mm)")
    ax.set_title(title, fontsize=9)
axes[0].set_ylabel("z (mm)")
plt.show()

# The narrow window spreads the brighter half of the tissue over all the grey
# levels. The darker half of the tissue falls below the window and turns as
# black as the background, so the outline is lost.
```

## What you learned

- Start from the figure: read the coarsest level that has enough voxels for
  it, and a finer level only for the region that needs it.
- `scale` and `translation` give `imshow` its `extent`: axes in physical units
  and true proportions.
- The display window is a choice. Percentiles of the part of the image that
  matters make it one you can state.
- A projection is not a slice. Say which projection a figure shows.
- OME-Zarr metadata can carry a channel's name and colour.
