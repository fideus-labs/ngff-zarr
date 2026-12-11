# SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC
# SPDX-License-Identifier: MIT
"""Multiscale-level coordinateTransformations read as transform objects."""

import json

import numpy as np
import pytest
from ngff_zarr import (
    from_ome_zarr,
    to_multiscales,
    to_ngff_image,
    to_ome_zarr,
    upgrade_ome_zarr,
)


@pytest.mark.parametrize("version", ["0.4", "0.5"])
def test_multiscale_level_scale_validates(tmp_path, version):
    store = tmp_path / "image.ome.zarr"
    image = to_ngff_image(np.zeros((8, 8), np.uint8), dims=("y", "x"))
    to_ome_zarr(store, to_multiscales(image, scale_factors=[]), version=version)

    doc_path = store / (".zattrs" if version == "0.4" else "zarr.json")
    doc = json.loads(doc_path.read_text())
    attrs = doc if version == "0.4" else doc["attributes"]["ome"]
    multiscales = attrs["multiscales"][0]
    multiscales["coordinateTransformations"] = [{"type": "scale", "scale": [2.0, 3.0]}]
    doc_path.write_text(json.dumps(doc))

    multiscales = from_ome_zarr(store, validate=True)
    assert multiscales.images[0].data.shape == (8, 8)


@pytest.mark.parametrize("version", ["0.4", "0.5"])
def test_multiscale_level_transforms_apply_to_every_image(tmp_path, version):
    # A multiscale-level scale and translation apply to every dataset, after
    # the dataset's own transforms.
    store = tmp_path / "image.ome.zarr"
    image = to_ngff_image(
        np.zeros((8, 8), np.uint8),
        dims=("y", "x"),
        scale={"y": 0.5, "x": 0.5},
        translation={"y": 1.0, "x": 2.0},
    )
    to_ome_zarr(store, to_multiscales(image, scale_factors=[2]), version=version)

    doc_path = store / (".zattrs" if version == "0.4" else "zarr.json")
    doc = json.loads(doc_path.read_text())
    attrs = doc if version == "0.4" else doc["attributes"]["ome"]
    multiscales = attrs["multiscales"][0]
    multiscales["coordinateTransformations"] = [
        {"type": "scale", "scale": [2.0, 3.0]},
        {"type": "translation", "translation": [10.0, -1.0]},
    ]
    doc_path.write_text(json.dumps(doc))

    expected = []
    for dataset in multiscales["datasets"]:
        transforms = {
            t["type"]: t[t["type"]] for t in dataset["coordinateTransformations"]
        }
        scale = transforms["scale"]
        translation = transforms.get("translation", [0.0, 0.0])
        expected.append(
            (
                {"y": scale[0] * 2.0, "x": scale[1] * 3.0},
                {"y": translation[0] * 2.0 + 10.0, "x": translation[1] * 3.0 - 1.0},
            )
        )

    read = from_ome_zarr(store)
    assert [(im.scale, im.translation) for im in read.images] == expected

    # Writing the image again, or upgrading the store, keeps its physical space.
    copy = tmp_path / "copy.ome.zarr"
    to_ome_zarr(copy, read, version="0.5")
    upgraded = tmp_path / "upgraded.ome.zarr"
    upgrade_ome_zarr(store, upgraded, version="0.6")
    for path in (copy, upgraded):
        again = from_ome_zarr(path)
        assert [(im.scale, im.translation) for im in again.images] == expected
