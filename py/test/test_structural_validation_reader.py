# SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC
# SPDX-License-Identifier: MIT
"""Reader-integration tests for strict structural validation.

These exercise the image read path
(:meth:`~ngff_zarr.v04.zarr_metadata.Metadata._from_zarr_attrs` via
:func:`~ngff_zarr.from_ngff_zarr`) rather than the rule functions in isolation:

* a valid array round-tripped through :func:`~ngff_zarr.to_ngff_zarr` and read
  back with ``validate=True`` passes both the schema and structural layers;
* an on-disk store whose ``.zattrs`` violates one structural rule (a ``scale``
  vector whose length disagrees with the axis count -- a v0.4 MUST that the JSON
  Schema cannot express) raises
  :class:`~ngff_zarr.structural_validation.ValidationError` under
  ``validate=True`` but reads silently under the default ``validate=False``.

``validate=True`` runs the JSON-Schema pass first, so these tests require the
optional ``jsonschema`` dependency.
"""

import numpy as np
import pytest
import zarr
from ngff_zarr import from_ngff_zarr, to_multiscales, to_ngff_image, to_ngff_zarr
from ngff_zarr.validate import ValidationError as MetadataValidationError
from packaging import version

pytest.importorskip("jsonschema", reason="jsonschema required for validate=True")

# OME-Zarr v0.5 requires a Zarr v3 store, which zarr-python only writes at
# >= 3.0.0b1. The CI matrix exercises legs pinned to zarr 2.x (v0.4 only), where
# ``to_ngff_zarr(..., version="0.5")`` raises; skip the v0.5-writing tests there.
requires_zarr_v3 = pytest.mark.skipif(
    version.parse(zarr.__version__) < version.parse("3.0.0b1"),
    reason="OME-Zarr v0.5 requires zarr-python >= 3.0.0b1",
)


def _write_valid_2d_store(dest) -> str:
    """Write a valid 2D ``(y, x)`` two-level multiscales to directory *dest*."""
    store = str(dest)
    array = np.random.random((32, 16)).astype("float32")
    multiscales = to_multiscales(array, [2])
    to_ngff_zarr(store, multiscales, version="0.4")
    return store


def test_valid_roundtrip_passes_strict_validation(tmp_path):
    store = _write_valid_2d_store(tmp_path / "valid.zarr")
    multiscales = from_ngff_zarr(store, validate=True)
    assert multiscales is not None


def _write_valid_2d_store_v05(dest) -> str:
    """Write a valid 2D ``(y, x)`` two-level v0.5 multiscales to *dest*."""
    store = str(dest)
    array = np.random.random((32, 16)).astype("float32")
    multiscales = to_multiscales(array, [2])
    to_ngff_zarr(store, multiscales, version="0.5")
    return store


@requires_zarr_v3
def test_valid_v05_roundtrip_passes_strict_validation(tmp_path):
    # A clean v0.5 store passes strict validation: the reader hoists
    # ``ome.version`` so the structural pass sees v0.5, and the new namespacing
    # rules accept it (no leaked group-level key, no contradictory zarr_format).
    store = _write_valid_2d_store_v05(tmp_path / "valid_v05.zarr")
    multiscales = from_ngff_zarr(store, validate=True)
    assert multiscales is not None


@requires_zarr_v3
@pytest.mark.parametrize(
    "version", ["0.4", pytest.param("0.5", marks=requires_zarr_v3)]
)
def test_extra_passthrough_is_never_serialized(version, tmp_path):
    # ``Metadata.extra`` is a read-side validation aid (it captures leaked
    # group-level keys for the v0.5 namespacing rules). It must never reach the
    # written store: the write path serializes the metadata dataclass via
    # ``asdict``, which would otherwise emit an ``extra: {}`` key on every entry.
    # ``_pop_metadata_optionals`` drops it; this guards that drop in both layouts.
    store = str(tmp_path / "store.zarr")
    array = np.random.random((32, 16)).astype("float32")
    multiscales = to_multiscales(array, [2])
    to_ngff_zarr(store, multiscales, version=version)

    attrs = zarr.open_group(store, mode="r").attrs.asdict()
    entry = (
        attrs["ome"]["multiscales"][0] if version == "0.5" else attrs["multiscales"][0]
    )
    assert "extra" not in entry, (
        f"v{version}: 'extra' leaked into the written multiscale entry: {sorted(entry)}"
    )


def test_clean_roundtrip_read_has_empty_extra(tmp_path):
    # ``Metadata.extra`` captures only leaked / mis-namespaced keys. A clean
    # library-authored store must therefore read back with an empty ``extra`` --
    # in particular the serializer-written JSON-LD ``@type`` (``"ngff:Image"``)
    # is a recognized entry field, not a leak, so it must not appear in ``extra``.
    # (v0.4 is asserted directly: its returned Metadata carries ``extra``; the
    # v0.5 conversion drops ``extra`` from its returned object, so this read-side
    # contract is the v0.4 parser's to keep.)
    store = _write_valid_2d_store(tmp_path / "valid.zarr")
    multiscales = from_ngff_zarr(store, validate=True)
    assert multiscales.metadata.extra == {}


@requires_zarr_v3
def test_v05_store_with_a_null_version_is_refused(tmp_path):
    # From 0.5 ``ome.version`` MUST be a version string.
    store = _write_valid_2d_store_v05(tmp_path / "valid_v05.zarr")
    root = zarr.open_group(store, mode="r+")
    attrs = root.attrs.asdict()
    ome = attrs["ome"]
    ome["version"] = None
    root.attrs["ome"] = ome

    with pytest.raises(MetadataValidationError, match="version"):
        from_ngff_zarr(store, validate=True)


@requires_zarr_v3
@requires_zarr_v3
def test_v05_store_without_a_version_is_refused(tmp_path):
    # From 0.5 ``ome.version`` MUST be present.
    store = _write_valid_2d_store_v05(tmp_path / "valid_v05.zarr")
    root = zarr.open_group(store, mode="r+")
    attrs = root.attrs.asdict()
    ome = attrs["ome"]
    del ome["version"]
    root.attrs["ome"] = ome

    with pytest.raises(MetadataValidationError, match="NGFF-GN-001"):
        from_ngff_zarr(store, validate=True)


def _add_out_of_vocabulary_orientation(entry: dict) -> None:
    """Give the entry's first (spatial) axis an orientation RFC 4 does not define."""
    entry["axes"][0]["orientation"] = {
        "type": "anatomical",
        "value": "up-to-down",
    }


def test_v04_pre_rfc4_orientation_reads_cleanly_when_validating(tmp_path):
    # RFC 4 orientation is normative from OME-Zarr 0.9.dev1 only; a 0.4 store
    # whose orientation value is outside the RFC 4 vocabulary must read cleanly
    # under validate=True.
    store = _write_valid_2d_store(tmp_path / "valid.zarr")
    root = zarr.open_group(str(store), mode="r+")
    attrs = root.attrs.asdict()
    _add_out_of_vocabulary_orientation(attrs["multiscales"][0])
    root.attrs["multiscales"] = attrs["multiscales"]

    multiscales = from_ngff_zarr(store, validate=True)
    assert multiscales is not None


@requires_zarr_v3
def test_v05_pre_rfc4_orientation_reads_cleanly_when_validating(tmp_path):
    # The v0.5 read path shares the v0.4 parser and its RFC 4 hook; the same
    # out-of-vocabulary orientation must read cleanly at 0.5 too.
    store = _write_valid_2d_store_v05(tmp_path / "valid_v05.zarr")
    root = zarr.open_group(str(store), mode="r+")
    attrs = root.attrs.asdict()
    ome = attrs["ome"]
    _add_out_of_vocabulary_orientation(ome["multiscales"][0])
    root.attrs["ome"] = ome

    multiscales = from_ngff_zarr(store, validate=True)
    assert multiscales is not None


def test_scale_length_violation_raises_only_when_validating(tmp_path):
    store = _write_valid_2d_store(tmp_path / "valid.zarr")
    # Corrupt one dataset's scale to length 3 against the 2-axis (y, x) image.
    # This stays schema-valid (scale has >= 2 entries) but breaks NGFF-CT-004.
    root = zarr.open_group(store, mode="r+")
    attrs = root.attrs.asdict()
    dataset0 = attrs["multiscales"][0]["datasets"][0]
    for transform in dataset0["coordinateTransformations"]:
        if transform.get("type") == "scale":
            transform["scale"] = [1.0, 1.0, 1.0]
    root.attrs["multiscales"] = attrs["multiscales"]

    with pytest.raises(MetadataValidationError, match="NGFF-CT-004"):
        from_ngff_zarr(store, validate=True)

    # The same corrupted store reads cleanly when validation is disabled.
    multiscales = from_ngff_zarr(store, validate=False)
    assert multiscales is not None


def _write_czyx_store(dest, version) -> str:
    """Write a valid ``(c, z, y, x)`` two-level multiscales at *version*."""
    store = str(dest)
    image = to_ngff_image(np.zeros((2, 4, 8, 8), dtype="uint8"), dims=list("czyx"))
    to_ngff_zarr(store, to_multiscales(image, [2]), version=version)
    return store


def _edit_ome(store, edit) -> None:
    """Apply *edit* to the ``ome`` attributes of a Zarr v3 store."""
    root = zarr.open_group(store, mode="r+")
    ome = root.attrs.asdict()["ome"]
    edit(ome)
    root.attrs["ome"] = ome


_WINDOW = {"min": 0.0, "max": 1.0, "start": 0.0, "end": 1.0}


@requires_zarr_v3
def test_a_v06_read_runs_the_axis_rules(tmp_path):
    # Two channel axes pass the 0.6 axes schema; NGFF-AX-004 refuses them.
    store = _write_czyx_store(tmp_path / "v06.zarr", "0.6")

    def two_channel_axes(ome):
        for system in ome["multiscales"][0]["coordinateSystems"]:
            system["axes"][1] = {"name": "c2", "type": "channel"}

    _edit_ome(store, two_channel_axes)

    with pytest.raises(MetadataValidationError) as exc_info:
        from_ngff_zarr(store, validate=True)
    assert {problem.code for problem in exc_info.value.problems} == {"NGFF-AX-004"}

    assert from_ngff_zarr(store, validate=False) is not None


@requires_zarr_v3
def test_a_0_9_dev1_channel_may_hold_any_color(tmp_path):
    # 0.9.dev1 lists the channel color among the fields a channel MAY hold,
    # with no MUST on its format, unlike 0.5 and 0.6 (NGFF-OM-001).
    store = _write_czyx_store(tmp_path / "v09.zarr", "0.9.dev1")
    channel = {"color": "ZZZZZZ", "window": _WINDOW}
    _edit_ome(store, lambda ome: ome.update(omero={"channels": [channel]}))

    assert from_ngff_zarr(store, validate=True) is not None


@requires_zarr_v3
@pytest.mark.parametrize("version", ["0.5", "0.6"])
def test_a_channel_without_a_color_is_refused_when_validating(tmp_path, version):
    # The 0.5 and 0.6 image schemas do not require ``color``; the spec text does.
    store = _write_czyx_store(tmp_path / "store.zarr", version)
    _edit_ome(store, lambda ome: ome.update(omero={"channels": [{"window": _WINDOW}]}))

    with pytest.raises(MetadataValidationError, match="NGFF-OM-003"):
        from_ngff_zarr(store, validate=True)

    channel = from_ngff_zarr(store, validate=False).metadata.omero.channels[0]
    assert channel.color is None


def _add_label(store, name, version) -> str:
    """Write a label image under ``labels/<name>`` of *store* and list it."""
    label = f"{store}/labels/{name}"
    image = to_ngff_image(np.zeros((32, 16), dtype="uint8"), dims=["y", "x"])
    to_ngff_zarr(label, to_multiscales(image, [2]), version=version)
    _edit_ome(label, lambda ome: ome.update({"image-label": {}}))
    labels = zarr.open_group(f"{store}/labels", mode="a")
    labels.attrs["ome"] = {"version": version, "labels": [name]}
    return label


@requires_zarr_v3
def test_a_reference_to_a_system_the_label_does_not_declare_is_refused(tmp_path):
    store = str(tmp_path / "v06.zarr")
    array = np.random.random((32, 16)).astype("float32")
    to_ngff_zarr(store, to_multiscales(array, [2]), version="0.6")
    _add_label(store, "cells", "0.6")

    def to_label(name):
        def edit(ome):
            ome["multiscales"][0]["coordinateTransformations"] = [
                {
                    "type": "identity",
                    "input": {"name": "intrinsic"},
                    "output": {"name": name, "path": "labels/cells"},
                }
            ]

        return edit

    _edit_ome(store, to_label("intrinsic"))
    assert from_ngff_zarr(store, validate=True) is not None

    _edit_ome(store, to_label("elsewhere"))
    with pytest.raises(MetadataValidationError, match="NGFF-CT-013"):
        from_ngff_zarr(store, validate=True)


@requires_zarr_v3
def test_an_intermediate_label_group_with_metadata_is_refused(tmp_path):
    store = _write_valid_2d_store_v05(tmp_path / "image.zarr")
    _add_label(store, "organs/liver", "0.5")
    organs = zarr.open_group(f"{store}/labels/organs", mode="a")
    assert from_ngff_zarr(store, validate=True) is not None

    organs.attrs["ome"] = {"version": "0.5"}
    with pytest.raises(MetadataValidationError, match="NZ-LB-001"):
        from_ngff_zarr(store, validate=True)


@requires_zarr_v3
def test_a_labels_group_whose_ome_is_not_an_object_is_refused(tmp_path):
    store = _write_valid_2d_store_v05(tmp_path / "image.zarr")
    zarr.open_group(f"{store}/labels", mode="a").attrs["ome"] = []
    with pytest.raises(MetadataValidationError, match="'ome' is not a JSON object"):
        from_ngff_zarr(store, validate=True)


@requires_zarr_v3
def test_a_nested_label_naming_the_image_by_another_path_is_counted(tmp_path):
    # labels/organs/liver reaches the image with three steps up.
    store = _write_valid_2d_store_v05(tmp_path / "image.zarr")
    label = _add_label(store, "organs/liver", "0.5")
    zarr.open_group(f"{store}/labels/organs", mode="a")
    _edit_ome(label, lambda ome: ome["multiscales"][0]["datasets"].pop())
    _edit_ome(
        label,
        lambda ome: ome.update({"image-label": {"source": {"image": "../../../"}}}),
    )
    with pytest.raises(MetadataValidationError, match="NGFF-IL-002"):
        from_ngff_zarr(store, validate=True)


@requires_zarr_v3
def test_a_missing_matrix_array_is_a_coded_problem(tmp_path):
    store = str(tmp_path / "v06.zarr")
    to_ngff_zarr(store, to_multiscales(np.zeros((16, 16), "uint8"), [2]), version="0.6")

    def rotate(ome):
        entry = ome["multiscales"][0]
        entry["coordinateSystems"].append(
            {"name": "turned", "axes": entry["coordinateSystems"][0]["axes"]}
        )
        entry["coordinateTransformations"] = [
            {
                "type": "rotation",
                "path": "coordinateTransformations/missing",
                "input": {"name": "intrinsic"},
                "output": {"name": "turned"},
            }
        ]

    _edit_ome(store, rotate)
    with pytest.raises(MetadataValidationError, match="NGFF-CT-028"):
        from_ngff_zarr(store, validate=True)
