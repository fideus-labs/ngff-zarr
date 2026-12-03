# SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC
# SPDX-License-Identifier: MIT
import warnings
from pathlib import Path

import numpy as np
import pytest
import zarr
from ngff_zarr import (
    NgffMultiscales,
    from_ngff_zarr,
    from_ome_zarr,
    to_multiscales,
    to_ngff_image,
    to_ngff_zarr,
    to_ome_zarr,
    validate,
)
from ngff_zarr.validate import ValidationError
from packaging import version

zarr_version = version.parse(zarr.__version__)
zarr_version_major = zarr_version.major

# OME-Zarr v0.5 and v0.6 require a Zarr v3 store, which zarr-python only writes
# at >= 3.0.0b1. The CI matrix exercises legs pinned to zarr 2.x (v0.4 only),
# where ``to_ngff_zarr(..., version="0.5")`` raises; skip those tests there.
requires_zarr_v3 = pytest.mark.skipif(
    zarr_version < version.parse("3.0.0b1"),
    reason="OME-Zarr v0.5 and v0.6 require zarr-python >= 3.0.0b1",
)


def check_valid_ngff(multiscale: NgffMultiscales, tmp_path: Path):
    store = tmp_path / "test.ome.zarr"
    version = "0.4"
    to_ngff_zarr(store, multiscale, version=version)
    format_kwargs = {}
    if version and zarr_version_major >= 3:
        format_kwargs = {"zarr_format": 2} if version == "0.4" else {"zarr_format": 3}
    root = zarr.open_group(store, mode="r", **format_kwargs)

    validate(root.attrs.asdict())
    # Need to add NGFF metadata property
    # validate(ngff, strict=True)

    from_ngff_zarr(store, validate=True, version=version)


def test_y_x_valid_ngff(tmp_path):
    array = np.random.random((32, 16))
    multiscale = to_multiscales(array, [2, 4])

    check_valid_ngff(multiscale, tmp_path)


def test_validate_0_1():
    test_store = Path(__file__).parent / "data" / "input" / "v01" / "6001251.zarr"
    multiscales = from_ngff_zarr(test_store, validate=True, version="0.1")
    # The read path normalizes byte order to the host's: zarr-python keeps the
    # explicit stored order character ("<"/">"), zarrista decodes straight to
    # native ("="); both are the native dtype.
    assert multiscales.images[0].data.dtype.isnative


def test_validate_0_1_no_version():
    test_store = Path(__file__).parent / "data" / "input" / "v01" / "6001251.zarr"
    from_ngff_zarr(test_store, validate=True, version="0.1")


def test_validate_0_2():
    test_store = Path(__file__).parent / "data" / "input" / "v02" / "6001240.zarr"
    multiscales = from_ngff_zarr(test_store, validate=True, version="0.2")
    print(multiscales)


def test_validate_0_2_no_version():
    test_store = Path(__file__).parent / "data" / "input" / "v02" / "6001240.zarr"
    from_ngff_zarr(test_store, validate=True)


def test_validate_0_3():
    test_store = Path(__file__).parent / "data" / "input" / "v03" / "9528933.zarr"
    multiscales = from_ngff_zarr(test_store, validate=True, version="0.3")
    print(multiscales)


def test_validate_0_3_no_version():
    test_store = Path(__file__).parent / "data" / "input" / "v03" / "9528933.zarr"
    from_ngff_zarr(test_store, validate=True)


def _write_valid_2d_store_v05(store: Path) -> Path:
    """Write a valid 2D ``(y, x)`` two-level v0.5 multiscales to a store."""
    array = np.random.random((32, 16)).astype("float32")
    to_ngff_zarr(store, to_multiscales(array, [2]), version="0.5")
    return store


@requires_zarr_v3
def test_validate_v05_wrapped_instance(tmp_path):
    # The public ``validate`` entry point checks a v0.5 store against the v0.5
    # image schema, which requires the ``ome`` namespace wrapper. The full root
    # attributes (``{"ome": {...}}``) validate; the unwrapped ``ome`` content
    # does not (it lacks the required top-level ``ome`` wrapper), proving the
    # vendored v0.5 schema -- not the v0.4 schema -- is what runs.
    pytest.importorskip("jsonschema")

    store = _write_valid_2d_store_v05(tmp_path / "v05.ome.zarr")
    root_attrs = zarr.open_group(store, mode="r").attrs.asdict()

    validate(root_attrs, version="0.5", model="image")
    with pytest.raises(ValidationError, match="'ome' is a required property"):
        validate(root_attrs["ome"], version="0.5", model="image")


@requires_zarr_v3
def test_validate_v05_schema_active_on_read_path(tmp_path):
    # The read path validates the ``ome``-wrapped instance against the v0.5
    # image schema. A duplicate multiscale entry violates the schema's
    # ``uniqueItems`` constraint -- a pure schema concern the structural rules
    # (which inspect only ``multiscales[0]``) do not check -- so it is rejected
    # under ``validate=True`` and read silently under ``validate=False``.
    pytest.importorskip("jsonschema")

    store = _write_valid_2d_store_v05(tmp_path / "v05.ome.zarr")
    root = zarr.open_group(store, mode="r+")
    attrs = root.attrs.asdict()
    ome = attrs["ome"]
    ome["multiscales"] = [ome["multiscales"][0], ome["multiscales"][0]]
    root.attrs["ome"] = ome

    with pytest.raises(ValidationError):
        from_ngff_zarr(store, validate=True)

    multiscales = from_ngff_zarr(store, validate=False)
    assert multiscales is not None


def _write_valid_3d_store_v06(store: Path) -> Path:
    """Write a valid 3D ``(z, y, x)`` two-level v0.6 multiscales to a store."""
    array = np.random.random((4, 8, 8)).astype("float32")
    to_ngff_zarr(store, to_multiscales(array, [2]), version="0.6")
    return store


@requires_zarr_v3
def test_validate_v06_resolves_split_schema_refs(tmp_path):
    # From v0.6 the image schema reaches coordinate systems and coordinate
    # transformations through the absolute ``$id`` URLs of sibling schema
    # files. Validation is offline, so every bundled file has to be in the
    # reference registry; without them this raised an unresolvable-reference
    # error on the writer's own output rather than validating it.
    pytest.importorskip("jsonschema")

    store = _write_valid_3d_store_v06(tmp_path / "v06.ome.zarr")
    root_attrs = zarr.open_group(store, mode="r").attrs.asdict()

    validate(root_attrs, version="0.6", model="image")


@requires_zarr_v3
def test_validate_v06_accepts_the_on_disk_version_string(tmp_path):
    # A v0.6 store records the released tag the bundled schemas carry, taken
    # from ``V06_ONDISK_VERSION``, the one place the tag lives. The string
    # read back from disk is a valid ``version`` for the schema API.
    pytest.importorskip("jsonschema")
    from ngff_zarr import V06_ONDISK_VERSION

    store = _write_valid_3d_store_v06(tmp_path / "v06.ome.zarr")
    root_attrs = zarr.open_group(store, mode="r").attrs.asdict()
    on_disk_version = root_attrs["ome"]["version"]
    assert on_disk_version == "0.6"
    assert on_disk_version == V06_ONDISK_VERSION.value

    validate(root_attrs, version=on_disk_version, model="image")


@requires_zarr_v3
def test_validate_v06_checks_an_earlier_prerelease_tag_as_0_6(tmp_path):
    # Earlier releases wrote the 0.6 pre-release tag 0.6.dev4, which the
    # bundled schemas no longer list. validate gives the reader's verdict: a
    # warning, then the document checked as 0.6.
    pytest.importorskip("jsonschema")

    store = _write_valid_3d_store_v06(tmp_path / "image.ome.zarr")
    root_attrs = zarr.open_group(str(store), mode="r").attrs.asdict()
    root_attrs["ome"]["version"] = "0.6.dev4"

    with pytest.warns(UserWarning, match="superseded 0.6 pre-release tag"):
        validate(root_attrs)


@requires_zarr_v3
def test_v06_write_refuses_a_top_level_transform_without_references(tmp_path):
    # From 0.6 a multiscale-level transform maps between two named coordinate
    # systems and the schema requires both references. The writer refuses the
    # model up front rather than producing a store its own validated reader
    # rejects; with the references present the store validates.
    from ngff_zarr.v06.zarr_metadata import CoordinateSystemIdentifier, Scale

    array = np.random.random((4, 8, 8)).astype("float32")
    multiscales = to_multiscales(array, [2])
    multiscales.metadata.coordinateTransformations = [Scale(scale=[2.0, 2.0, 2.0])]

    with pytest.raises(ValueError, match="names no input coordinate system"):
        to_ome_zarr(tmp_path / "refused.ome.zarr", multiscales, version="0.6")

    intrinsic = multiscales.metadata.intrinsic_coordinate_system.name
    multiscales.metadata.coordinateTransformations = [
        Scale(
            scale=[2.0, 2.0, 2.0],
            input=CoordinateSystemIdentifier(name=intrinsic),
            output=CoordinateSystemIdentifier(name=intrinsic),
        )
    ]
    store = tmp_path / "written.ome.zarr"
    to_ome_zarr(store, multiscales, version="0.6")
    pytest.importorskip("jsonschema")
    validate(zarr.open_group(str(store), mode="r").attrs.asdict(), version="0.6")


def test_a_version_that_cannot_carry_top_level_transforms_refuses_them(tmp_path):
    # ``to_version`` converts the model to the target version's shape, and a
    # shape with no ``coordinateTransformations`` field dropped the transforms
    # in that conversion: the store was written, the entry was gone, and the
    # only witness was a reader finding None where a transform was declared.
    # An RFC-5 entry cannot exist before 0.6, so the writer must say so
    # rather than write a store that silently is not what was declared.
    from ngff_zarr.v06.zarr_metadata import Axis as AxisV06
    from ngff_zarr.v06.zarr_metadata import (
        CoordinateSystem,
        CoordinateSystemIdentifier,
        Displacements,
    )

    array = np.random.random((3, 4, 8, 8)).astype("float32")
    multiscales = to_multiscales(array, [])
    physical = CoordinateSystem(
        name="physical",
        axes=[AxisV06(name=name, type="space", unit=None) for name in ("z", "y", "x")],
    )
    reference = CoordinateSystemIdentifier(name="physical")
    multiscales.metadata.coordinateSystems = [
        *multiscales.metadata.coordinateSystems,
        physical,
    ]
    multiscales.metadata.coordinateTransformations = [
        Displacements(
            input=reference,
            output=reference,
            path=multiscales.metadata.datasets[0].path,
            interpolation="linear",
        )
    ]

    with pytest.raises(ValueError, match="would drop them silently"):
        to_ome_zarr(tmp_path / "dropped.ome.zarr", multiscales, version="0.4")


def test_the_04_legal_top_level_scale_is_written(tmp_path):
    # OME-Zarr 0.4 allows a multiscale-level scale/translation applying to
    # every resolution, and the writer serializes that form: the refusal is
    # for the transforms a version has no shape for, not for these.
    import dataclasses

    from ngff_zarr.v04.zarr_metadata import Scale as ScaleV04

    array = np.random.random((4, 8, 8)).astype("float32")
    multiscales = to_multiscales(array, [])
    metadata = multiscales.metadata.to_version("0.4")
    metadata.coordinateTransformations = [ScaleV04(scale=[2.0, 2.0, 2.0])]

    store = tmp_path / "kept.ome.zarr"
    to_ome_zarr(
        store, dataclasses.replace(multiscales, metadata=metadata), version="0.4"
    )

    written = zarr.open_group(str(store), mode="r").attrs.asdict()
    assert written["multiscales"][0]["coordinateTransformations"] == [
        {"scale": [2.0, 2.0, 2.0], "type": "scale"}
    ]


@requires_zarr_v3
def test_read_warns_on_a_superseded_0_6_tag_and_validates_the_rest(tmp_path):
    # A store tagged with an earlier 0.6 pre-release differs from a valid store
    # in that string alone. The validating reader says so and checks the rest
    # of the document with the tag substituted, rather than fail on the one
    # thing ``upgrade_ome_zarr`` exists to rewrite.
    pytest.importorskip("jsonschema")

    store = _write_valid_3d_store_v06(tmp_path / "image.ome.zarr")
    root = zarr.open_group(str(store), mode="r+")
    ome = dict(root.attrs["ome"])
    ome["version"] = "0.6.dev4"
    root.attrs["ome"] = ome

    with pytest.warns(UserWarning, match="superseded 0.6 pre-release tag '0.6.dev4'"):
        multiscales = from_ome_zarr(store, validate=True)
    assert len(multiscales.images) == 2


@requires_zarr_v3
def test_read_accepts_the_0_6rc0_tag_without_substitution(tmp_path):
    # The final ``_version.schema`` lists ``0.6rc0`` next to ``0.6``, so a
    # store an earlier release tagged with it validates as written: nothing
    # is substituted and nothing is reported. It is read as the 0.6 family.
    pytest.importorskip("jsonschema")
    from ngff_zarr._supported_versions import NgffVersion
    from ngff_zarr.parse_metadata import _detect_version
    from ngff_zarr.v06.zarr_metadata import Metadata as V06Metadata

    store = _write_valid_3d_store_v06(tmp_path / "image.ome.zarr")
    root = zarr.open_group(str(store), mode="r+")
    ome = dict(root.attrs["ome"])
    ome["version"] = "0.6rc0"
    root.attrs["ome"] = ome
    root_attrs = zarr.open_group(str(store), mode="r").attrs.asdict()
    assert root_attrs["ome"]["version"] == "0.6rc0"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        multiscales = from_ome_zarr(store, validate=True)
    assert [w for w in caught if issubclass(w.category, UserWarning)] == []
    assert len(multiscales.images) == 2
    assert isinstance(multiscales.metadata, V06Metadata)
    assert _detect_version(root_attrs) is NgffVersion.V06


@requires_zarr_v3
def test_read_does_not_substitute_a_tag_no_release_wrote(tmp_path):
    # Only the tag an earlier release wrote is substituted. A 0.6 tag no
    # release wrote is checked as given, and the schema rejects it, so it is
    # not passed off as one of the accepted tags.
    pytest.importorskip("jsonschema")

    store = _write_valid_3d_store_v06(tmp_path / "image.ome.zarr")
    root = zarr.open_group(str(store), mode="r+")
    ome = dict(root.attrs["ome"])
    ome["version"] = "0.6.dev5"
    root.attrs["ome"] = ome

    with (
        warnings.catch_warnings(record=True) as caught,
        pytest.raises(ValidationError, match="'0.6.dev5' is not one of"),
    ):
        warnings.simplefilter("always")
        from_ome_zarr(store, validate=True)
    assert [w for w in caught if issubclass(w.category, UserWarning)] == []


@requires_zarr_v3
def test_read_still_rejects_a_defect_behind_a_superseded_0_6_tag(tmp_path):
    # The substitution covers the tag and nothing else.
    pytest.importorskip("jsonschema")

    store = _write_valid_3d_store_v06(tmp_path / "image.ome.zarr")
    root = zarr.open_group(str(store), mode="r+")
    ome = dict(root.attrs["ome"])
    ome["version"] = "0.6.dev4"
    del ome["multiscales"][0]["coordinateSystems"]
    root.attrs["ome"] = ome

    with (
        pytest.warns(UserWarning, match="superseded"),
        pytest.raises(ValidationError),
    ):
        from_ome_zarr(store, validate=True)


@requires_zarr_v3
def test_validate_v06_rejects_invalid_metadata(tmp_path):
    # Resolving the references must not turn validation into a no-op: dropping
    # a required property still fails.
    pytest.importorskip("jsonschema")

    store = _write_valid_3d_store_v06(tmp_path / "v06.ome.zarr")
    root_attrs = zarr.open_group(store, mode="r").attrs.asdict()
    del root_attrs["ome"]["multiscales"][0]["coordinateSystems"]

    with pytest.raises(ValidationError, match="'coordinateSystems' is a required"):
        validate(root_attrs, version="0.6", model="image")


@requires_zarr_v3
def test_validate_v06_schema_active_on_read_path(tmp_path):
    # The v0.6 read path validated nothing while the split-schema references
    # were unresolvable. As for v0.5, a duplicate multiscale entry violates the
    # schema's ``uniqueItems`` constraint -- a pure schema concern the
    # structural rules (which inspect only ``multiscales[0]``) do not check --
    # so it is rejected under ``validate=True`` and read silently otherwise.
    pytest.importorskip("jsonschema")

    store = _write_valid_3d_store_v06(tmp_path / "v06.ome.zarr")
    assert from_ngff_zarr(store, validate=True) is not None

    root = zarr.open_group(store, mode="r+")
    attrs = root.attrs.asdict()
    ome = attrs["ome"]
    ome["multiscales"] = [ome["multiscales"][0], ome["multiscales"][0]]
    root.attrs["ome"] = ome

    with pytest.raises(ValidationError):
        from_ngff_zarr(store, validate=True)

    multiscales = from_ngff_zarr(store, validate=False)
    assert multiscales is not None


@pytest.mark.parametrize(
    "ngff_version",
    [
        "0.4",
        pytest.param("0.5", marks=requires_zarr_v3),
        pytest.param("0.6", marks=requires_zarr_v3),
    ],
)
def test_validate_strict_image_schema(ngff_version, tmp_path):
    # Every ``strict_image`` schema wraps its base schema by absolute ``$id``
    # URL, and the pre-0.6 ones omit ``$schema`` entirely. Both have to be
    # handled for the strict models to run at all.
    pytest.importorskip("jsonschema")

    store = tmp_path / "strict.ome.zarr"
    array = np.random.random((4, 8, 8)).astype("float32")
    to_ngff_zarr(store, to_multiscales(array, [2]), version=ngff_version)
    root_attrs = zarr.open_group(store, mode="r").attrs.asdict()

    validate(root_attrs, version=ngff_version, model="image", strict=True)


def test_load_schema_rejects_unbundled_version():
    # The version reaches the loader straight from a store's own metadata, so
    # it is matched against the bundled directory names rather than joined onto
    # the path as given. An unbundled version names the ones that are bundled
    # instead of surfacing a filesystem path.
    from ngff_zarr.validate import load_schema

    for unbundled in ("0.7", "latest", "", "../../../../etc", "/etc"):
        with pytest.raises(ValueError) as excinfo:
            load_schema(version=unbundled)
        message = str(excinfo.value)
        assert "0.4" in message
        assert "spec/" not in message


def _ref_urls(node) -> list:
    """Every ``$ref`` value under ``node``, in document order."""
    refs = []
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "$ref" and isinstance(value, str):
                refs.append(value)
            else:
                refs.extend(_ref_urls(value))
    elif isinstance(node, list):
        for item in node:
            refs.extend(_ref_urls(item))
    return refs


@requires_zarr_v3
def test_bundled_0_6_schemas_carry_the_release_tag(tmp_path):
    # The vendored ``spec/0.6`` schemas are the ``ome/ngff-spec`` 0.6 release:
    # every ``$id`` and cross-file ``$ref`` names the ``/0.6/`` tree, and the
    # only place the ``0.6rc0`` pre-release tag survives is the version enum,
    # which the release kept so rc0 stores validate as written. A pre-release
    # string still resolves to the same bundled tree as ``"0.6"``.
    import json

    pytest.importorskip("jsonschema")
    from ngff_zarr.validate import _schemas_dir, load_schema

    schemas_dir = _schemas_dir("0.6")
    names = sorted(e.name for e in schemas_dir.iterdir() if e.name.endswith(".schema"))
    assert len(names) == 19
    for name in names:
        text = schemas_dir.joinpath(name).read_text()
        contents = json.loads(text)
        assert contents["$id"].startswith(
            "https://ngff.openmicroscopy.org/0.6/schemas/"
        ), name
        for ref in _ref_urls(contents):
            if ref.startswith("http"):
                assert "/0.6/" in ref, (name, ref)
        if name != "_version.schema":
            assert "0.6rc0" not in text, name

    assert load_schema("0.6", "_version")["enum"] == ["0.6", "0.6rc0"]

    # A 0.6 pre-release string has no tree of its own; it resolves to the
    # release's, so the schema API accepts the tag either way.
    assert _schemas_dir("0.6rc0") == schemas_dir
    assert load_schema("0.6rc0", "image") == load_schema("0.6", "image")
    store = _write_valid_3d_store_v06(tmp_path / "v06.ome.zarr")
    root_attrs = zarr.open_group(store, mode="r").attrs.asdict()
    validate(root_attrs, version="0.6rc0", model="image")
    root_attrs["ome"]["version"] = "0.6rc0"
    validate(root_attrs, version="0.6rc0", model="image")
    validate(root_attrs, version="0.6", model="image")


@requires_zarr_v3
def test_read_path_rejects_a_forged_version_string(tmp_path):
    # ``from_ngff_zarr(store, version="0.6")`` bypasses version detection, so a
    # store's own ``ome.version`` is what selects the schema. A forged value
    # must be rejected as a version, not resolved as a path.
    pytest.importorskip("jsonschema")

    store = _write_valid_3d_store_v06(tmp_path / "v06.ome.zarr")
    root = zarr.open_group(store, mode="r+")
    attrs = root.attrs.asdict()
    ome = attrs["ome"]
    ome["version"] = "../../../../../../etc"
    root.attrs["ome"] = ome

    with pytest.raises(ValidationError, match="is not one of"):
        from_ngff_zarr(store, validate=True, version="0.6")


@pytest.mark.parametrize("values", [[2.0, 2.0], [2.0, 2.0, 2.0, 2.0]])
def test_a_transform_that_does_not_span_its_axes_is_refused(tmp_path, values):
    # The 0.4 and 0.5 models validate nothing of their own and the bundled
    # schemas constrain what these vectors hold, not how many: a scale of two
    # values over three axes was written, read back, and passed validate(),
    # while no consumer could apply it. Short and long both.
    import dataclasses

    from ngff_zarr.v04.zarr_metadata import Scale as ScaleV04

    array = np.random.random((4, 8, 8)).astype("float32")
    multiscales = to_multiscales(array, [])
    metadata = multiscales.metadata.to_version("0.4")
    metadata.coordinateTransformations = [ScaleV04(scale=list(values))]

    with pytest.raises(ValueError, match="NGFF-CT-004.*values for 3 axes"):
        to_ome_zarr(
            tmp_path / "refused.ome.zarr",
            dataclasses.replace(multiscales, metadata=metadata),
            version="0.4",
        )


def test_a_dataset_level_transform_is_checked_too(tmp_path):
    # The mainstream path: every store carries dataset-level transforms, and
    # they went unchecked at the same versions.
    import dataclasses

    from ngff_zarr.v04.zarr_metadata import Scale as ScaleV04

    array = np.random.random((4, 8, 8)).astype("float32")
    multiscales = to_multiscales(array, [])
    metadata = multiscales.metadata.to_version("0.4")
    metadata.datasets[0].coordinateTransformations = [ScaleV04(scale=[2.0, 2.0])]

    with pytest.raises(ValueError, match="dataset"):
        to_ome_zarr(
            tmp_path / "refused.ome.zarr",
            dataclasses.replace(multiscales, metadata=metadata),
            version="0.4",
        )


@requires_zarr_v3
def test_a_scale_nested_in_a_sequence_is_checked(tmp_path):
    # The mainstream 0.6 representation: a dataset's scale and translation sit
    # inside one TransformSequence, whose own attributes hold no vector. A gate
    # that reads only the outer transform checks nothing at the version where
    # every store is written this way.
    import dataclasses

    array = np.random.random((4, 8, 8)).astype("float32")
    multiscales = to_multiscales(array, [])
    metadata = multiscales.metadata.to_version("0.6")
    metadata.datasets[0].coordinateTransformations[0].transformations[0].scale = [
        2.0,
        2.0,
    ]

    with pytest.raises(ValueError, match="transformations\\[0\\]"):
        to_ome_zarr(
            tmp_path / "refused.ome.zarr",
            dataclasses.replace(multiscales, metadata=metadata),
            version="0.6",
        )


@requires_zarr_v3
def test_a_transform_spans_the_systems_it_names(tmp_path):
    # From 0.6 a transform maps from the intrinsic coordinate system to another
    # one the entry declares, and its vector has one value per axis of each.
    import dataclasses

    from ngff_zarr.v06.zarr_metadata import (
        Axis,
        CoordinateSystem,
        CoordinateSystemIdentifier,
        Scale,
    )

    image = to_ngff_image(
        np.zeros((4, 5, 6), dtype=np.float32),
        dims=["z", "y", "x"],
        scale={"z": 2.0, "y": 1.5, "x": 1.0},
        translation={"z": 5.0, "y": -3.0, "x": 7.0},
    )
    multiscales = to_multiscales(image, scale_factors=[], cache=False)
    metadata = multiscales.metadata.to_version("0.6")
    spatial = [Axis(name=name, type="space", unit=None) for name in ("z", "y", "x")]

    def with_scale(scale):
        return dataclasses.replace(
            multiscales,
            metadata=dataclasses.replace(
                metadata,
                coordinateSystems=[
                    *metadata.coordinateSystems,
                    CoordinateSystem(name="phys", axes=spatial),
                ],
                coordinateTransformations=[
                    Scale(
                        input=CoordinateSystemIdentifier(name="intrinsic"),
                        output=CoordinateSystemIdentifier(name="phys"),
                        scale=scale,
                    )
                ],
            ),
        )

    with pytest.raises(ValueError, match="NGFF-CT-015"):
        to_ome_zarr(tmp_path / "short.ome.zarr", with_scale([2.0, 2.0]), version="0.6")

    store = tmp_path / "named.ome.zarr"
    to_ome_zarr(store, with_scale([2.0, 2.0, 2.0]), version="0.6")

    back = from_ome_zarr(store, validate=True)
    entry = back.metadata.coordinateTransformations[0]
    assert entry.scale == [2.0, 2.0, 2.0]
    assert (entry.input.name, entry.output.name) == ("intrinsic", "phys")


@pytest.mark.parametrize(
    "name",
    ["../x", "..\\x", "a\\..\\..\\x", "C:\\x", "/x", "%2e%2e/x", ".%2e/x", "..%2fx"],
)
def test_a_label_name_that_leaves_its_group_is_not_followed(name):
    # The percent-encoded forms are what the TypeScript store resolver decodes.
    from ngff_zarr.validate import _group

    assert _group(None, name) is None


def test_a_validated_read_checks_the_array_headers(tmp_path):
    """The rules read the shape and data type of each dataset's array."""
    pytest.importorskip("jsonschema")
    import json

    image = to_ngff_image(np.zeros((16, 16), dtype=np.uint8), dims=["y", "x"])
    store = tmp_path / "image.ome.zarr"
    to_ome_zarr(store, to_multiscales(image, scale_factors=[2]), version="0.6")
    root = json.loads((store / "zarr.json").read_text())
    paths = [d["path"] for d in root["attributes"]["ome"]["multiscales"][0]["datasets"]]

    array_json = store / paths[1] / "zarr.json"
    array_doc = json.loads(array_json.read_text())
    array_json.write_text(json.dumps({**array_doc, "data_type": "uint16"}))
    with pytest.raises(ValidationError, match="NGFF-DS-008"):
        from_ome_zarr(store, validate=True)

    array_json.write_text(json.dumps(array_doc))
    root["attributes"]["ome"]["multiscales"][0]["datasets"][1]["path"] = "missing"
    root["attributes"]["ome"]["multiscales"][0]["datasets"][1][
        "coordinateTransformations"
    ][0]["input"]["path"] = "missing"
    (store / "zarr.json").write_text(json.dumps(root))
    with pytest.raises(ValidationError, match="NGFF-DS-004"):
        from_ome_zarr(store, validate=True)


def test_a_validated_0_5_read_checks_the_dimension_names(tmp_path):
    """From 0.5 each array names its dimensions after the axes."""
    pytest.importorskip("jsonschema")
    import json

    image = to_ngff_image(np.zeros((16, 16), dtype=np.uint8), dims=["y", "x"])
    store = tmp_path / "image.ome.zarr"
    to_ome_zarr(store, to_multiscales(image, scale_factors=[2]), version="0.5")
    root = json.loads((store / "zarr.json").read_text())
    path = root["attributes"]["ome"]["multiscales"][0]["datasets"][0]["path"]
    array_json = store / path / "zarr.json"
    array_doc = json.loads(array_json.read_text())
    assert array_doc["dimension_names"] == ["y", "x"]
    from_ome_zarr(store, validate=True)

    for names, code in ((None, "NGFF-AX-007"), (["x", "y"], "NGFF-AX-008")):
        array_json.write_text(json.dumps({**array_doc, "dimension_names": names}))
        with pytest.raises(ValidationError, match=code):
            from_ome_zarr(store, validate=True)


def test_a_validated_read_checks_the_label_images_listed(tmp_path):
    """A label image the labels group lists is there, with as many datasets
    as the image."""
    pytest.importorskip("jsonschema")
    import json

    image = to_ngff_image(np.zeros((16, 16), dtype=np.uint8), dims=["y", "x"])
    store = tmp_path / "image.ome.zarr"
    to_ome_zarr(store, to_multiscales(image, scale_factors=[2]), version="0.5")
    labels = store / "labels"
    labels.mkdir()
    group = {"zarr_format": 3, "node_type": "group"}
    attributes = {"ome": {"version": "0.5", "labels": ["cells"]}}
    (labels / "zarr.json").write_text(json.dumps({**group, "attributes": attributes}))
    with pytest.raises(ValidationError, match="NGFF-LB-002"):
        from_ome_zarr(store, validate=True)

    to_ome_zarr(
        labels / "cells", to_multiscales(image, scale_factors=[]), version="0.5"
    )
    with pytest.raises(ValidationError, match="NGFF-IL-002"):
        from_ome_zarr(store, validate=True)
