# SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC
# SPDX-License-Identifier: MIT
from pathlib import Path

import numpy as np
import pytest
import zarr
from ngff_zarr import from_ome_zarr, to_multiscales, to_ngff_image, to_ome_zarr
from packaging import version

zarr_version = version.parse(zarr.__version__)

# Skip tests if zarr version is less than 3.0.0b1
pytestmark = pytest.mark.skipif(
    zarr_version < version.parse("3.0.0b1"), reason="zarr version < 3.0.0b1"
)


@pytest.mark.parametrize(
    "input_version, output_version",
    [
        ("0.4", "0.5"),
        ("0.5", "0.4"),
        ("0.5", "0.6"),
        ("0.6", "0.5"),
    ],
)
def test_conversion(input_version, output_version, tmp_path):
    test_store = Path(__file__).parent / "data" / "input" / "v04" / "6001240.zarr"
    # The IDR sample's label image has one more dataset than the image
    # (NGFF-IL-002), so it is read without validation.
    multiscales = from_ome_zarr(test_store, version="0.4")

    store = tmp_path / "input.ome.zarr"
    to_ome_zarr(store, multiscales, version=input_version)
    from_ome_zarr(store, validate=True, version=input_version)

    new_store = tmp_path / "output.ome.zarr"
    to_ome_zarr(new_store, multiscales, version=output_version)
    from_ome_zarr(new_store, validate=True, version=output_version)


@pytest.mark.parametrize("ome_zarr_version", ["0.4", "0.5", "0.6"])
def test_read_dims_is_tuple(ome_zarr_version, tmp_path):
    # Every version reads dims back as a tuple, so image.dims == ("z", "y", "x").
    image = to_ngff_image(np.zeros((4, 8, 8), np.uint8), dims=["z", "y", "x"])
    store = tmp_path / "image.ome.zarr"
    to_ome_zarr(
        store, to_multiscales(image, scale_factors=[]), version=ome_zarr_version
    )

    for level in from_ome_zarr(store).images:
        assert level.dims == ("z", "y", "x"), level.dims
