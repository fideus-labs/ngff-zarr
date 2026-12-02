# SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC
# SPDX-License-Identifier: MIT
"""Scenes: images that share a spatial relationship (OME-Zarr 0.6, GH #563)."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import packaging.version
import pytest
import zarr
from ngff_zarr import (
    CoordinateSystem,
    CoordinateSystemIdentifier,
    NgffMultiscales,
    NgffScene,
    from_ome_zarr,
    to_multiscales,
    to_ngff_image,
    to_ome_zarr,
)
from ngff_zarr._matrix_transform_arrays import write_matrix_arrays
from ngff_zarr._zarrista_utils import create_zarrista_group
from ngff_zarr.rfc9_zip import write_store_to_zip
from ngff_zarr.scene import _scene_from_dict
from ngff_zarr.v06.zarr_metadata import (
    Affine,
    Axis,
    Bijection,
    Displacements,
    MapAxis,
    Rotation,
    TransformSequence,
    Translation,
)

pytest.importorskip("jsonschema", reason="schema checks need the validate extra")

from ngff_zarr.validate import ValidationError
from ngff_zarr.validate import validate as validate_ngff

FIXTURES = Path(__file__).parent / "fixtures" / "scene"


def _tile(seed: int):
    rng = np.random.default_rng(seed)
    data = rng.integers(0, 255, (16, 16), dtype=np.uint8)
    image = to_ngff_image(
        data,
        dims=["y", "x"],
        scale={"y": 0.5, "x": 0.5},
        axes_units={"y": "micrometer", "x": "micrometer"},
    )
    return data, to_multiscales(image, scale_factors=[2])


def _world() -> CoordinateSystem:
    return CoordinateSystem(
        name="world",
        axes=[
            Axis(name="y", type="space", unit="micrometer"),
            Axis(name="x", type="space", unit="micrometer"),
        ],
    )


def _to_world(path: str, offset: tuple[float, float]) -> Translation:
    return Translation(
        translation=list(offset),
        input=CoordinateSystemIdentifier(path=path, name="intrinsic"),
        output=CoordinateSystemIdentifier(name="world"),
        name=f"{path} to world",
    )


def _tiles_scene(paths=("tile_0", "tile_1")):
    pixels, images, transforms = {}, {}, []
    for index, path in enumerate(paths):
        pixels[path], images[path] = _tile(index)
        transforms.append(_to_world(path, (0.0, 8.0 * index)))
    scene = NgffScene(
        images=images,
        coordinateTransformations=transforms,
        coordinateSystems=[_world()],
    )
    return pixels, scene


def _root_document(store: Path) -> dict:
    return json.loads((store / "zarr.json").read_text())


def test_scene_round_trip(tmp_path):
    pixels, scene = _tiles_scene()
    store = tmp_path / "tiles.ome.zarr"
    scene.to_ome_zarr(store)

    document = _root_document(store)
    ome = document["attributes"]["ome"]
    assert ome["version"] == "0.6"
    assert ome["scene"]["coordinateSystems"][0]["name"] == "world"
    assert ome["scene"]["coordinateTransformations"][1] == {
        "type": "translation",
        "translation": [0.0, 8.0],
        "name": "tile_1 to world",
        "input": {"path": "tile_1", "name": "intrinsic"},
        "output": {"name": "world"},
    }
    validate_ngff(document["attributes"], version="0.6", model="scene")
    assert "tile_0/scale0/image" in document["consolidated_metadata"]["metadata"]

    read = NgffScene.from_ome_zarr(store, validate=True)
    assert list(read.images) == ["tile_0", "tile_1"]
    for path, data in pixels.items():
        np.testing.assert_array_equal(read.images[path].images[0].data, data)
        assert read.images[path].metadata.coordinateSystems[0].name == "intrinsic"
    assert read.coordinateSystems == [_world()]
    assert read.coordinateTransformations == scene.coordinateTransformations


def test_scene_matrices_are_stored_in_arrays(tmp_path):
    _, scene = _tiles_scene()
    matrix = [[1.0, 0.0, 0.1], [0.0, 1.0, 8.2]]
    scene.coordinateTransformations[1] = Affine(
        affine=matrix,
        input=CoordinateSystemIdentifier(path="tile_1", name="intrinsic"),
        output=CoordinateSystemIdentifier(name="world"),
        name="tile_1",
    )
    store = tmp_path / "tiles.ome.zarr"
    to_ome_zarr(store, scene)

    document = _root_document(store)
    scene_document = document["attributes"]["ome"]["scene"]
    path = "coordinateTransformations/tile_1"
    assert scene_document["coordinateTransformations"][1] == {
        "type": "affine",
        "path": path,
        "name": "tile_1",
        "input": {"path": "tile_1", "name": "intrinsic"},
        "output": {"name": "world"},
    }
    assert path in document["consolidated_metadata"]["metadata"]
    validate_ngff(document["attributes"], version="0.6", model="scene")

    read = NgffScene.from_ome_zarr(store, validate=True)
    affine = read.coordinateTransformations[1]
    assert affine == replace(scene.coordinateTransformations[1], path=path)
    assert np.asarray(affine.affine).tobytes() == np.asarray(matrix).tobytes()

    # A rewrite of what was read keeps the matrix at the path it was read from,
    # and writes it again over the array a store already names there.
    copy_store = tmp_path / "copy.ome.zarr"
    to_ome_zarr(copy_store, read)
    to_ome_zarr(copy_store, read, overwrite=False)
    assert _root_document(copy_store)["attributes"]["ome"]["scene"] == scene_document
    assert NgffScene.from_ome_zarr(copy_store).coordinateTransformations[1] == affine


def test_a_stored_rotation_is_checked_when_validating(tmp_path):
    _, scene = _tiles_scene()
    scene.coordinateTransformations[1] = Rotation(
        rotation=[[2.0, 0.0], [0.0, 1.0]],
        input=CoordinateSystemIdentifier(path="tile_1", name="intrinsic"),
        output=CoordinateSystemIdentifier(name="world"),
    )
    store = tmp_path / "tiles.ome.zarr"
    with pytest.raises(ValidationError, match="NGFF-CT-027"):
        to_ome_zarr(store, scene)
    scene.coordinateTransformations[1].rotation = [[1.0, 0.0], [0.0, 1.0]]
    to_ome_zarr(store, scene)
    scene_document = _root_document(store)["attributes"]["ome"]["scene"]
    written = scene_document["coordinateTransformations"][1]
    assert "rotation" not in written
    write_matrix_arrays(store, {written["path"]: np.array([[2.0, 0.0], [0.0, 1.0]])})
    read = from_ome_zarr(store, kind="scene")
    assert read.coordinateTransformations[1].rotation == [[2.0, 0.0], [0.0, 1.0]]
    with pytest.raises(ValidationError, match="NGFF-CT-027"):
        from_ome_zarr(store, kind="scene", validate=True)
    # A write that names the stored matrix by path checks it as the read does.
    scene.coordinateTransformations[1].rotation = []
    scene.coordinateTransformations[1].path = written["path"]
    with pytest.raises(ValidationError, match="NGFF-CT-027"):
        to_ome_zarr(store, scene, overwrite=False)
    # It is measured against the two 2D image systems it joins.
    scene.coordinateTransformations[1].output = CoordinateSystemIdentifier(
        path="tile_0", name="intrinsic"
    )
    write_matrix_arrays(store, {written["path"]: np.eye(3)})
    with pytest.raises(ValidationError, match="NGFF-CT-030"):
        to_ome_zarr(store, scene, overwrite=False)
    write_matrix_arrays(store, {written["path"]: np.eye(2)})
    to_ome_zarr(store, scene, overwrite=False)


def test_a_scene_without_a_version_is_refused_before_its_matrices_are_read(tmp_path):
    _, scene = _tiles_scene()
    scene.coordinateTransformations[1] = Rotation(
        rotation=[[1.0, 0.0], [0.0, 1.0]],
        input=CoordinateSystemIdentifier(path="tile_1", name="intrinsic"),
        output=CoordinateSystemIdentifier(name="world"),
    )
    store = tmp_path / "tiles.ome.zarr"
    to_ome_zarr(store, scene)
    document = _root_document(store)
    ome = document["attributes"]["ome"]
    del ome["version"]
    ome["scene"]["coordinateTransformations"][1]["path"] = "nowhere"
    (store / "zarr.json").write_text(json.dumps(document))

    with pytest.raises(ValidationError, match="NGFF-GN-001"):
        from_ome_zarr(store, kind="scene", validate=True)


@pytest.mark.skipif(
    packaging.version.parse(zarr.__version__).major < 3,
    reason="Zarr v3 stores need zarr-python >= 3",
)
def test_nested_image_paths_open_with_zarr_python(tmp_path):
    pixels, scene = _tiles_scene(("sample/instrument1", "sample/instrument2"))
    store = tmp_path / "scene.ome.zarr"
    to_ome_zarr(store, scene)

    group = zarr.open_group(store, mode="r")
    assert isinstance(group["sample"], zarr.Group)
    assert "multiscales" in group["sample/instrument2"].attrs["ome"]
    np.testing.assert_array_equal(
        group["sample/instrument1/scale0/image"][:], pixels["sample/instrument1"]
    )
    assert list(from_ome_zarr(store, kind="scene").images) == list(pixels)


def test_scene_in_ozx_archive_reads(tmp_path):
    pixels, scene = _tiles_scene()
    matrix = [[1.0, 0.0, 0.0], [0.0, 1.0, 8.0]]
    scene.coordinateTransformations[1] = Affine(
        affine=matrix,
        input=CoordinateSystemIdentifier(path="tile_1", name="intrinsic"),
        output=CoordinateSystemIdentifier(name="world"),
    )
    store = tmp_path / "tiles.ome.zarr"
    to_ome_zarr(store, scene)
    archive = tmp_path / "tiles.ozx"
    with pytest.raises(ValueError, match="written to a directory path"):
        to_ome_zarr(archive, scene)
    write_store_to_zip(store, archive, version="0.6")

    read = from_ome_zarr(archive, kind="scene")
    np.testing.assert_array_equal(
        read.images["tile_1"].images[0].data, pixels["tile_1"]
    )
    assert read.coordinateTransformations[1].input.path == "tile_1"
    # The matrix array is read from the archive too.
    assert read.coordinateTransformations[1].affine == matrix


def test_overwrite_false_keeps_root_attributes(tmp_path):
    _, scene = _tiles_scene()
    store = tmp_path / "tiles.ome.zarr"
    create_zarrista_group(store, {"myorg:note": "kept"}, 3)
    to_ome_zarr(store, scene, overwrite=False)
    attrs = _root_document(store)["attributes"]
    assert attrs["myorg:note"] == "kept"
    assert "scene" in attrs["ome"]


def _tile_0_to(name: str, path: str | None = None) -> Translation:
    return Translation(
        translation=[0.0, 0.0],
        input=CoordinateSystemIdentifier(path="tile_0", name="intrinsic"),
        output=CoordinateSystemIdentifier(path=path, name=name),
    )


@pytest.mark.parametrize(
    ("transforms", "match"),
    [
        ([], "at least one coordinate transformation"),
        ([_to_world("tile_9", (0.0, 0.0))], "does not contain"),
        ([_tile_0_to("universe")], "NGFF-SC-006"),
        (
            [_tile_0_to("physical", path="tile_1"), _to_world("tile_0", (0.0, 0.0))],
            "which declares",
        ),
        (
            [
                Translation(
                    translation=[0.0, 0.0],
                    input=CoordinateSystemIdentifier(path="tile_0"),
                    output=CoordinateSystemIdentifier(name="world"),
                )
            ],
            "must name a coordinate system",
        ),
        ([_to_world("tile_0", (0.0, 0.0))], "NGFF-CT-042"),
    ],
)
def test_write_refuses_unresolved_or_disconnected_scenes(tmp_path, transforms, match):
    _, scene = _tiles_scene()
    scene.coordinateTransformations = transforms
    store = tmp_path / "tiles.ome.zarr"
    with pytest.raises(ValueError, match=match):
        to_ome_zarr(store, scene)
    assert not store.exists()


def test_write_refuses_duplicate_or_empty_system_names(tmp_path):
    _, scene = _tiles_scene()
    scene.coordinateSystems = [_world(), _world()]
    with pytest.raises(ValidationError, match="NGFF-CS-003"):
        to_ome_zarr(tmp_path / "tiles.ome.zarr", scene)


def test_scene_axis_model_follows_the_version(tmp_path):
    # Six space axes break the 0.6 axis rules and are allowed from 0.9.dev1.
    axes = [Axis(name=n, type="space") for n in "abcdef"]
    scene = NgffScene(
        images={},
        coordinateSystems=[
            CoordinateSystem(name="a", axes=axes),
            CoordinateSystem(name="b", axes=axes),
        ],
        coordinateTransformations=[
            Translation(
                translation=[0.0] * 6,
                input=CoordinateSystemIdentifier(name="a"),
                output=CoordinateSystemIdentifier(name="b"),
            )
        ],
    )
    with pytest.raises(ValueError, match=r"scene.coordinateSystems\[0\].axes"):
        to_ome_zarr(tmp_path / "v06.ome.zarr", scene)
    to_ome_zarr(tmp_path / "dev1.ome.zarr", scene, version="0.9.dev1")
    read = from_ome_zarr(tmp_path / "dev1.ome.zarr", kind="scene", validate=True)
    assert [axis.name for axis in read.coordinateSystems[0].axes] == list("abcdef")

    # Axis names stay unique within a system at every version.
    for system in scene.coordinateSystems:
        system.axes = [Axis(name="x", type="space"), Axis(name="x", type="space")]
    scene.coordinateTransformations[0].translation = [0.0, 0.0]
    with pytest.raises(ValidationError, match="NGFF-AX-001"):
        to_ome_zarr(tmp_path / "repeated.ome.zarr", scene, version="0.9.dev1")


def test_write_refuses_vectors_that_do_not_span_their_systems(tmp_path):
    _, scene = _tiles_scene()
    scene.coordinateTransformations[0].translation = [0.0, 0.0, 0.0]
    with pytest.raises(
        ValueError, match="NGFF-CT-015.*translation gives 3 values for 2 axes"
    ):
        to_ome_zarr(tmp_path / "tiles.ome.zarr", scene)


def test_write_refuses_transforms_the_reader_rejects(tmp_path):
    _, scene = _tiles_scene()
    scene.coordinateTransformations[0] = MapAxis(
        mapAxis=[0, 1, 2],
        input=CoordinateSystemIdentifier(path="tile_0", name="intrinsic"),
        output=CoordinateSystemIdentifier(name="world"),
    )
    with pytest.raises(
        ValueError, match="NGFF-CT-017.*mapAxis gives 3 indices for 2 axes"
    ):
        to_ome_zarr(tmp_path / "tiles.ome.zarr", scene)


def _displacement_field(components: int = 2):
    import dask.array as da
    from ngff_zarr import AxisType, NgffImage

    field = NgffImage(
        data=da.zeros((components, 16, 16), dtype=np.float32),
        dims=("c", "y", "x"),
        scale={"c": 1.0, "y": 0.5, "x": 0.5},
        translation={"c": 0.0, "y": 0.0, "x": 0.0},
        axes_types={"c": AxisType.Displacement},
    )
    return to_multiscales(field, scale_factors=[])


def test_scene_with_a_displacement_field_between_two_images(tmp_path):
    from ngff_zarr import from_ome_zarr

    _, scene = _tiles_scene()
    field_path = "coordinateTransformations/dfield"
    warp = Displacements(
        path=field_path,
        interpolation="linear",
        input=CoordinateSystemIdentifier(path="tile_0", name="intrinsic"),
        output=CoordinateSystemIdentifier(path="tile_1", name="intrinsic"),
    )
    scene.coordinateTransformations.append(warp)
    # A matrix named like the field gets the next free path below the group.
    scene.coordinateTransformations.append(
        Affine(
            affine=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            input=CoordinateSystemIdentifier(path="tile_0", name="intrinsic"),
            output=CoordinateSystemIdentifier(name="world"),
            name="dfield",
        )
    )
    store = tmp_path / "registered.ome.zarr"

    with pytest.raises(ValueError, match="write those first"):
        to_ome_zarr(store, scene)
    with pytest.raises(ValueError, match="which the store does not hold"):
        to_ome_zarr(store, scene, overwrite=False)
    assert not store.exists()

    to_ome_zarr(store / field_path, _displacement_field(), version="0.6")
    to_ome_zarr(store, scene, overwrite=False)
    document = _root_document(store)
    consolidated = document["consolidated_metadata"]["metadata"]
    assert "coordinateTransformations" in consolidated
    assert f"{field_path}/scale0/image" in consolidated

    read = from_ome_zarr(store, kind="scene", validate=True)
    assert read.coordinateTransformations[2] == warp
    assert read.coordinateTransformations[3].path == f"{field_path}_1"
    assert f"{field_path}_1" in consolidated
    field = from_ome_zarr(store / read.coordinateTransformations[2].path)
    assert [axis.type for axis in field.metadata.coordinateSystems[0].axes] == [
        "displacement",
        "space",
        "space",
    ]


def _warped_tiles(field_path: str = "dfield") -> NgffScene:
    """The two tiles, the second reached from the first through a field."""
    _, scene = _tiles_scene()
    scene.coordinateTransformations.append(
        Displacements(
            path=field_path,
            input=CoordinateSystemIdentifier(path="tile_0", name="intrinsic"),
            output=CoordinateSystemIdentifier(path="tile_1", name="intrinsic"),
        )
    )
    return scene


def _field_of(shape, dims):
    from ngff_zarr import to_ngff_image

    field = to_ngff_image(np.zeros(shape, np.float32), dims=list(dims))
    field.axes_types = {"c": "displacement"}
    return to_multiscales(field, scale_factors=[])


@pytest.mark.parametrize(
    ("shape", "dims", "code"),
    [
        # Three displacements for 2D tiles.
        ((3, 16, 16), "cyx", "NGFF-CT-035"),
        # A 3D field holds itself together, but the scene joins 2D tiles.
        ((3, 4, 16, 16), "czyx", "NGFF-CT-033"),
    ],
)
def test_a_scene_field_is_checked_against_the_tiles_it_joins(
    tmp_path, shape, dims, code
):
    from ngff_zarr import from_ome_zarr

    store = tmp_path / "registered.ome.zarr"
    to_ome_zarr(store / "dfield", _field_of(shape, dims), version="0.6")
    with pytest.raises(ValidationError, match=code):
        to_ome_zarr(store, _warped_tiles(), overwrite=False)

    # A field replaced after the scene was written is caught on a validated read.
    to_ome_zarr(store / "dfield", _field_of((2, 16, 16), "cyx"), version="0.6")
    to_ome_zarr(store, _warped_tiles(), overwrite=False)
    assert from_ome_zarr(store, kind="scene", validate=True) is not None
    to_ome_zarr(store / "dfield", _field_of(shape, dims), version="0.6")
    with pytest.raises(ValidationError, match=code):
        from_ome_zarr(store, kind="scene", validate=True)


def test_write_refuses_paths_outside_the_scene(tmp_path):
    _, scene = _tiles_scene(("../tile_0", "tile_1"))
    with pytest.raises(ValueError, match="relative path below the scene group"):
        to_ome_zarr(tmp_path / "tiles.ome.zarr", scene)


def test_write_refuses_a_matrix_path_that_overlaps_an_image(tmp_path):
    _, scene = _tiles_scene()
    scene.coordinateTransformations[1] = Affine(
        affine=[[1.0, 0.0, 0.0], [0.0, 1.0, 8.0]],
        path="tile_1",
        input=CoordinateSystemIdentifier(path="tile_1", name="intrinsic"),
        output=CoordinateSystemIdentifier(name="world"),
    )
    store = tmp_path / "tiles.ome.zarr"
    with pytest.raises(ValueError, match="overlaps 'tile_1'"):
        to_ome_zarr(store, scene)
    assert not store.exists()

    # An image holding the matrix group leaves no free path for a matrix.
    _, scene = _tiles_scene(("tile_0", "coordinateTransformations"))
    scene.coordinateTransformations[1] = Affine(
        affine=[[1.0, 0.0, 0.0], [0.0, 1.0, 8.0]],
        input=CoordinateSystemIdentifier(
            path="coordinateTransformations", name="intrinsic"
        ),
        output=CoordinateSystemIdentifier(name="world"),
    )
    with pytest.raises(ValueError, match="already holds that path"):
        to_ome_zarr(store, scene)
    assert not store.exists()


def test_write_refuses_versions_before_0_6(tmp_path):
    _, scene = _tiles_scene()
    with pytest.raises(ValueError, match="0.6"):
        to_ome_zarr(tmp_path / "tiles.ome.zarr", scene, version="0.5")


def test_a_validated_read_reports_a_missing_image(tmp_path):
    import shutil

    _, scene = _tiles_scene()
    store = tmp_path / "tiles.ome.zarr"
    to_ome_zarr(store, scene)
    shutil.rmtree(store / "tile_1")
    with pytest.raises(ValidationError, match="NGFF-SC-007.*'tile_1'"):
        from_ome_zarr(store, kind="scene", validate=True)


def test_read_validates_references_against_the_store(tmp_path):
    _, scene = _tiles_scene()
    store = tmp_path / "tiles.ome.zarr"
    to_ome_zarr(store, scene, consolidate_metadata=False)
    document = _root_document(store)
    del document["attributes"]["ome"]["scene"]["coordinateSystems"]
    (store / "zarr.json").write_text(json.dumps(document))

    read = from_ome_zarr(store, kind="scene")
    assert read.coordinateSystems is None
    with pytest.raises(ValidationError, match="NGFF-SC-006"):
        from_ome_zarr(store, kind="scene", validate=True)

    document["attributes"]["ome"]["scene"]["coordinateTransformations"] = []
    (store / "zarr.json").write_text(json.dumps(document))
    with pytest.raises(ValidationError):
        from_ome_zarr(store, kind="scene", validate=True)


@pytest.mark.parametrize(
    "path",
    [
        "../tile_0",
        "..\\tile_0",
        "%2e%2e/tile_0",
        "%2e%2e%2ftile_0",
        "/tile_0",
        "C:/tile_0",
        "C:tile_0",
    ],
)
def test_read_refuses_image_paths_outside_the_scene(tmp_path, path):
    _, scene = _tiles_scene()
    store = tmp_path / "tiles.ome.zarr"
    to_ome_zarr(store, scene, consolidate_metadata=False)
    document = _root_document(store)
    transforms = document["attributes"]["ome"]["scene"]["coordinateTransformations"]
    transforms[0]["input"]["path"] = path
    (store / "zarr.json").write_text(json.dumps(document))
    with pytest.raises(ValueError, match="relative path below the scene group"):
        from_ome_zarr(store, kind="scene")


def test_the_kind_option_selects_what_a_store_holds(tmp_path):
    _, multiscales = _tile(0)
    image = tmp_path / "image.ome.zarr"
    to_ome_zarr(image, multiscales, version="0.6")
    assert isinstance(from_ome_zarr(image), NgffMultiscales)
    assert isinstance(from_ome_zarr(image, kind="multiscales"), NgffMultiscales)
    with pytest.raises(ValueError, match="holds no scene"):
        NgffScene.from_ome_zarr(image)

    _, scene = _tiles_scene()
    store = tmp_path / "tiles.ome.zarr"
    to_ome_zarr(store, scene)
    assert isinstance(from_ome_zarr(store, kind="scene"), NgffScene)
    with pytest.raises(ValueError, match="kind='scene'"):
        from_ome_zarr(store)
    with pytest.raises(ValueError, match="kind='scene'"):
        from_ome_zarr(store, kind="multiscales")


def test_a_path_into_a_scene_reads_that_image(tmp_path):
    pixels, scene = _tiles_scene()
    store = tmp_path / "tiles.ome.zarr"
    to_ome_zarr(store, scene)
    image = from_ome_zarr(store / "tile_1")
    assert isinstance(image, NgffMultiscales)
    np.testing.assert_array_equal(image.images[0].data, pixels["tile_1"])


def _upstream(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text())["attributes"]


def test_upstream_stitching_example():
    attrs = _upstream("scene_stitching.json")
    validate_ngff(attrs, version="0.6", model="scene")
    systems, transforms = _scene_from_dict(attrs["ome"]["scene"], "0.6")
    assert [system.name for system in systems] == ["world"]
    assert [axis.unit for axis in systems[0].axes] == ["micrometer", "micrometer"]
    assert [transform.input.path for transform in transforms] == [
        f"tile_{index}" for index in range(4)
    ]
    assert all(transform.input.name == "physical" for transform in transforms)
    assert all(transform.output.name == "world" for transform in transforms)
    assert transforms[3].translation == [276, 348]


def test_upstream_registration_example():
    attrs = _upstream("scene_registration.json")
    validate_ngff(attrs, version="0.6", model="scene")
    systems, transforms = _scene_from_dict(attrs["ome"]["scene"], "0.6")
    assert systems is None
    (bijection,) = transforms
    assert isinstance(bijection, Bijection)
    assert bijection.input == CoordinateSystemIdentifier(
        path="JRC2018F", name="physical"
    )
    assert bijection.output == CoordinateSystemIdentifier(path="FCWB", name="physical")
    assert isinstance(bijection.forward, TransformSequence)
    field = bijection.forward.transformations[0]
    assert isinstance(field, Displacements)
    assert field.path == "coordinateTransformations/dfield"
    assert field.interpolation == "linear"


def test_scene_axes_may_omit_type_or_carry_long_name():
    """The 0.6 schema requires only an axis name; extra keys are allowed."""
    systems, _ = _scene_from_dict(
        {
            "coordinateSystems": [
                {
                    "name": "world",
                    "axes": [{"name": "y", "longName": "rows"}, {"name": "x"}],
                }
            ]
        },
        "0.6",
    )
    assert [axis.name for axis in systems[0].axes] == ["y", "x"]


def test_a_scene_with_a_transformation_from_a_system_to_itself_reads_back(tmp_path):
    _, scene = _tiles_scene()
    scene.coordinateTransformations.append(
        Translation(
            translation=[1.0, 1.0],
            input=CoordinateSystemIdentifier(name="world"),
            output=CoordinateSystemIdentifier(name="world"),
        )
    )
    store = tmp_path / "tiles.ome.zarr"
    to_ome_zarr(store, scene)
    assert from_ome_zarr(store, kind="scene", validate=True) is not None


def test_an_image_that_breaks_a_rule_stops_the_scene_before_any_write(tmp_path):
    from ngff_zarr import Omero, OmeroChannel, OmeroWindow

    _, scene = _tiles_scene()
    window = OmeroWindow(min=0, max=255, start=0, end=255)
    scene.images["tile_1"].metadata.omero = Omero(
        channels=[OmeroChannel(color="xyz", window=window)]
    )
    store = tmp_path / "tiles.ome.zarr"
    with pytest.raises(ValidationError, match="NGFF-OM-001"):
        to_ome_zarr(store, scene)
    assert not store.exists()
