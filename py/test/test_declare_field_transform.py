# SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC
# SPDX-License-Identifier: MIT
from dataclasses import asdict

import numpy as np
import pytest
from ngff_zarr import (
    declare_field_transform,
    from_ome_zarr,
    ngff_displacement_field_to_itk_transform,
    to_multiscales,
    to_ngff_image,
    to_ome_zarr,
)


def _field_multiscales(seed=0, shape=(3, 4, 5, 6)):
    """A standalone displacement-field multiscales: component axis typed, spec
    component order (the i-th component displaces the i-th spatial axis)."""
    rng = np.random.default_rng(seed)
    data = rng.normal(scale=3.0, size=shape).astype(np.float64)
    image = to_ngff_image(
        data,
        dims=["c", "z", "y", "x"],
        scale={"c": 1.0, "z": 2.0, "y": 1.5, "x": 1.0},
        translation={"c": 0.0, "z": 5.0, "y": -3.0, "x": 7.0},
    )
    image.axes_types = {"c": "displacement"}
    return to_multiscales(image, scale_factors=[], cache=False)


def _image_multiscales():
    """The (z, y, x) image the field moves, with a second spatial system the
    transform maps it onto."""
    from ngff_zarr import CoordinateSystem
    from ngff_zarr.v06.zarr_metadata import Axis

    image = to_ngff_image(
        np.zeros((4, 5, 6), dtype=np.float32),
        dims=["z", "y", "x"],
        scale={"z": 2.0, "y": 1.5, "x": 1.0},
        translation={"z": 5.0, "y": -3.0, "x": 7.0},
    )
    multiscales = to_multiscales(image, scale_factors=[], cache=False)
    axes = [Axis(name=name, type="space", unit=None) for name in ("z", "y", "x")]
    multiscales.metadata.coordinateSystems = [
        *multiscales.metadata.coordinateSystems,
        CoordinateSystem(name="moving", axes=axes),
    ]
    return multiscales


def _declare(multiscales, **kwargs):
    return declare_field_transform(
        multiscales,
        path=kwargs.pop("path", "field"),
        input_system=kwargs.pop("input_system", "intrinsic"),
        output_system=kwargs.pop("output_system", "moving"),
        **kwargs,
    )


def _write(store, field):
    """The spec layout: the field in a subgroup, the image declaring it."""
    to_ome_zarr(store / "field", field, version="0.6")
    to_ome_zarr(store, _declare(_image_multiscales()), version="0.6", overwrite=False)


def test_a_declaration_round_trips_and_validates(tmp_path):
    store = tmp_path / "warped.ome.zarr"
    _write(store, _field_multiscales())

    back = from_ome_zarr(store, validate=True)
    [entry] = back.metadata.coordinateTransformations
    assert entry.type == "displacements"
    assert (entry.input.name, entry.output.name, entry.path) == (
        "intrinsic",
        "moving",
        "field",
    )


def test_the_declared_store_rebuilds_the_itk_field_it_encodes(tmp_path):
    # The point of declaring: this package's own reader can APPLY the store
    # with no other information. The rebuilt native ITK transform must move
    # points exactly as the field's values say -- component order and grid
    # geometry both, because either mistake still yields a plausible field.
    itk = pytest.importorskip("itk")

    multiscales = _field_multiscales()
    store = tmp_path / "warped.ome.zarr"
    _write(store, multiscales)

    [entry] = from_ome_zarr(store).metadata.coordinateTransformations
    back = from_ome_zarr(store / entry.path)
    wasm = ngff_displacement_field_to_itk_transform(entry, back, ["z", "y", "x"])
    rebuilt = itk.transform_from_dict(asdict(wasm[0]))
    if hasattr(rebuilt, "GetNthTransform"):
        rebuilt = rebuilt.GetNthTransform(0)

    field = np.asarray(multiscales.images[0].data)
    # The grid: index (k, j, i) sits at origin + index * spacing, and the
    # field's component m displaces spatial axis m (z, y, x). ITK speaks
    # (x, y, z), so the expectation reverses -- independently of the module.
    spacing = np.array([2.0, 1.5, 1.0])
    origin = np.array([5.0, -3.0, 7.0])
    for index in ((0, 0, 0), (1, 2, 3), (3, 4, 5)):
        point_zyx = origin + np.array(index) * spacing
        displaced_zyx = point_zyx + field[(slice(None), *index)]
        point_xyz = [float(value) for value in point_zyx[::-1]]
        expected_xyz = displaced_zyx[::-1]
        moved = np.array(rebuilt.TransformPoint(point_xyz))
        np.testing.assert_allclose(moved, expected_xyz, rtol=0, atol=1e-12)


def test_a_field_missing_a_component_is_refused_when_validating(tmp_path):
    from ngff_zarr.validate import ValidationError

    store = tmp_path / "warped.ome.zarr"
    _write(store, _field_multiscales(shape=(2, 4, 5, 6)))

    with pytest.raises(ValidationError, match="NGFF-CT-035"):
        from_ome_zarr(store, validate=True)


def test_a_field_without_its_array_is_refused_when_validating(tmp_path):
    import shutil

    from ngff_zarr.validate import ValidationError

    store = tmp_path / "warped.ome.zarr"
    field = _field_multiscales()
    _write(store, field)
    shutil.rmtree(store / "field" / field.metadata.datasets[0].path)

    with pytest.raises(ValidationError, match="NGFF-CT-031"):
        from_ome_zarr(store, validate=True)


def test_declaring_appends_to_existing_transformations():
    again = _declare(_declare(_image_multiscales()), interpolation="nearest")
    entries = again.metadata.coordinateTransformations
    assert [entry.interpolation for entry in entries] == ["linear", "nearest"]


def test_the_argument_is_not_mutated():
    multiscales = _image_multiscales()
    _declare(multiscales)
    assert not multiscales.metadata.coordinateTransformations


def test_a_named_system_that_is_not_declared_is_refused():
    with pytest.raises(ValueError, match="names no declared coordinate system"):
        _declare(_image_multiscales(), output_system="fixed")


def test_a_transform_away_from_the_intrinsic_system_is_refused():
    with pytest.raises(ValueError, match="intrinsic coordinate system"):
        _declare(_image_multiscales(), input_system="moving")


def test_named_systems_of_different_dimension_are_refused():
    # This package's own reader builds an ITK transform with one dimension for
    # both ends, so a 2D input against a 3D output is a declaration nothing
    # here can apply.
    from ngff_zarr import CoordinateSystem
    from ngff_zarr.v06.zarr_metadata import Axis

    multiscales = _image_multiscales()
    multiscales.metadata.coordinateSystems = [
        *multiscales.metadata.coordinateSystems,
        CoordinateSystem(
            name="flat", axes=[Axis(name=d, type="space", unit=None) for d in "yx"]
        ),
    ]
    with pytest.raises(ValueError, match="same dimension"):
        _declare(multiscales, output_system="flat")
