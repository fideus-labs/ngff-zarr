# SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC
# SPDX-License-Identifier: MIT
"""Unit tests for :mod:`ngff_zarr.structural_validation`.

One paired pass/fail test per structural rule: a shared, fully valid
``[c, y, x]`` two-level baseline (:func:`build_valid_metadata`) is mutated in
exactly one field to trip exactly one rule, asserting the raised
:class:`~ngff_zarr.structural_validation.ValidationError` carries the expected
:class:`~ngff_zarr.structural_validation.SpecRule` and a populated ``location``.
Each rule function is exercised directly so the violation is isolated to that
rule. Additional tests cover the public surface (enum values, option defaults,
error formatting) and the orchestrator's fail-fast ordering and the
``SCHEMA_ONLY`` short-circuit.
"""

import pytest
from ngff_zarr.structural_validation import (
    SpecRule,
    ValidateOptions,
    ValidationError,
    ValidationLevel,
    validate_axis_count,
    validate_spatial_axis_order,
    validate_structural,
)
from ngff_zarr.v04.zarr_metadata import (
    Axis,
    Dataset,
    Metadata,
    Scale,
)


def build_valid_metadata() -> Metadata:
    """Return a fully valid v0.4 ``[c, y, x]`` two-level multiscales metadata.

    Three axes (one channel, two space); two datasets, each with a single
    length-3 ``scale``; the second level is coarser than the first. This
    baseline passes every structural rule, so each test mutates exactly one
    field of a fresh copy to trip exactly one rule.
    """
    return Metadata(
        axes=[
            Axis(name="c", type="channel"),
            Axis(name="y", type="space"),
            Axis(name="x", type="space"),
        ],
        datasets=[
            Dataset(
                path="0",
                coordinateTransformations=[Scale([1.0, 1.0, 1.0])],
            ),
            Dataset(
                path="1",
                coordinateTransformations=[Scale([1.0, 2.0, 2.0])],
            ),
        ],
        coordinateTransformations=None,
    )


@pytest.fixture
def valid_metadata() -> Metadata:
    """A fresh, fully valid baseline metadata for each test."""
    return build_valid_metadata()


def test_axis_count_valid(valid_metadata):
    validate_axis_count(valid_metadata)


@pytest.mark.parametrize("count", [1, 6])
def test_axis_count_invalid(valid_metadata, count):
    valid_metadata.axes = [Axis(name="x", type="space") for _ in range(count)]
    with pytest.raises(ValidationError) as exc_info:
        validate_axis_count(valid_metadata)
    assert exc_info.value.rule == SpecRule.AXIS_COUNT
    assert exc_info.value.location == "multiscales[0].axes"


def test_spatial_axis_order_valid(valid_metadata):
    validate_spatial_axis_order(valid_metadata)


def test_spatial_axis_names_are_free(valid_metadata):
    # The spec only recommends ordering space axes zyx.
    valid_metadata.axes = [
        Axis(name="c", type="channel"),
        Axis(name="x", type="space"),
        Axis(name="y", type="space"),
    ]
    validate_spatial_axis_order(valid_metadata)


@pytest.mark.parametrize(
    "case, location",
    [
        ("too-many-spatial", "multiscales[0].axes"),
        ("too-few-spatial", "multiscales[0].axes"),
    ],
)
def test_spatial_axis_order_invalid(valid_metadata, case, location):
    if case == "too-few-spatial":
        # The bundled axes schemas state minContains: 2 for 'space'.
        valid_metadata.axes = [
            Axis(name="c", type="channel"),
            Axis(name="x", type="space"),
        ]
    else:
        # Four space axes exceed the v0.4 maximum of three.
        valid_metadata.axes = [
            Axis(name="z", type="space"),
            Axis(name="z", type="space"),
            Axis(name="y", type="space"),
            Axis(name="x", type="space"),
        ]
    with pytest.raises(ValidationError) as exc_info:
        validate_spatial_axis_order(valid_metadata)
    assert exc_info.value.rule == SpecRule.AXIS_ORDER
    assert exc_info.value.location == location


class _BackportStyleVersion(str):
    """A ``str`` subclass whose ``str()`` is not its value.

    This is how the ``str, Enum`` backport renders below Python 3.11, where the
    stdlib ``StrEnum`` is unavailable. Reproducing it here keeps the assertion
    below meaningful on every interpreter rather than only on 3.10.
    """

    def __str__(self) -> str:
        return "NgffVersion.V06"


def test_is_v06_version_accepts_enum_members_and_strings():
    """The v0.6 predicate must not depend on the Python version.

    ``NgffVersion`` is a stdlib ``StrEnum`` from 3.11 and a ``str, Enum``
    backport below it. Only the former renders as its value under ``str()``,
    so a ``str()``-based check silently returns ``False`` for enum members on
    3.10 -- the version the zarr-python 2 CI matrix runs. The 0.6 pre-release
    tags are plain strings (no longer enum members) and still count as v0.6.
    """
    from ngff_zarr._supported_versions import NgffVersion, is_v06_version

    assert is_v06_version(NgffVersion.V06)
    assert is_v06_version("0.6")
    assert is_v06_version("0.6.dev4")
    assert is_v06_version("0.6rc0")
    assert not is_v06_version(NgffVersion.V05)
    assert not is_v06_version("0.4")
    assert not is_v06_version(NgffVersion.V09dev1)
    assert not is_v06_version(None)
    assert not is_v06_version(6)
    # The value is what counts, not what ``str()`` renders.
    assert is_v06_version(_BackportStyleVersion("0.6.dev4"))
    assert not is_v06_version(_BackportStyleVersion("0.4"))


def test_spatial_axis_order_refuses_array_axes_without_space(valid_metadata):
    """The 0.4, 0.5 and 0.6 texts require 2 or 3 ``space`` axes in a
    multiscales, even where the 0.6 schema admits a system of ``array`` axes."""
    valid_metadata.axes = [Axis(name=f"i{i}", type="array") for i in range(3)]

    for version in ("0.4", "0.5", "0.6", None):
        with pytest.raises(ValidationError) as exc_info:
            validate_spatial_axis_order(valid_metadata, version)
        assert exc_info.value.rule == SpecRule.AXIS_ORDER


def test_spec_rule_values():
    assert SpecRule.AXIS_COUNT.value == "axis-count"
    assert SpecRule.AXIS_TYPE.value == "axis-type"
    assert SpecRule.AXIS_ORDER.value == "axis-order"
    assert SpecRule.SCALE_LENGTH_MISMATCH.value == "scale-length-mismatch"
    assert (
        SpecRule.GLOBAL_COORD_TRANSFORM_AFTER_PER_LEVEL.value
        == "global-coord-transform-after-per-level"
    )
    assert (
        SpecRule.DATASET_ORDER_HIGHEST_TO_LOWEST.value
        == "dataset-order-highest-to-lowest"
    )
    assert SpecRule.OMERO_CHANNEL_COLOR_FORMAT.value == "omero-channel-color-format"
    # Inheriting from str makes the kebab identifier the value for comparison.
    assert SpecRule.AXIS_COUNT == "axis-count"


def test_validation_level_default_is_strict():
    assert ValidateOptions().level == ValidationLevel.STRICT
    assert ValidationLevel.STRICT.value == "strict"
    assert ValidationLevel.SCHEMA_ONLY.value == "schema_only"


def test_validate_options_defaults():
    options = ValidateOptions()
    assert options.level == ValidationLevel.STRICT
    assert options.allow_unknown_fields is True


def test_validation_error_str():
    err = ValidationError(SpecRule.AXIS_COUNT, "found 6 axes", "multiscales[0].axes")
    assert str(err) == "Spec rule [axis-count] violated: found 6 axes"
    assert err.rule == SpecRule.AXIS_COUNT
    assert err.message == "found 6 axes"
    assert err.location == "multiscales[0].axes"


# ---------------------------------------------------------------------------
# Orchestrator tests
# ---------------------------------------------------------------------------


def test_validate_structural_accepts_valid(valid_metadata):
    # Default options (STRICT) and an explicit STRICT both accept the baseline.
    validate_structural(valid_metadata)
    validate_structural(valid_metadata, ValidateOptions(level=ValidationLevel.STRICT))


def test_validate_structural_reports_a_six_axis_model_through_the_rule_table(
    valid_metadata,
):
    names, types = "tcqzyx", ["time", "channel", "custom"] + ["space"] * 3
    valid_metadata.axes = [Axis(name=n, type=t) for n, t in zip(names, types)]
    with pytest.raises(ValidationError) as exc_info:
        validate_structural(valid_metadata)
    assert exc_info.value.rule == SpecRule.AXIS_COUNT
    codes = [p.code for p in exc_info.value.problems]
    assert codes[:2] == ["axis-count", "NGFF-AX-004"]
    # Four space axes break only the space axis count below 0.9.dev1.
    valid_metadata.axes = [Axis(name=n, type="space") for n in "wzyx"]
    valid_metadata.datasets = valid_metadata.datasets[:1]
    valid_metadata.datasets[0].coordinateTransformations = [Scale([1.0] * 4)]
    for version in ("0.4", "0.5"):
        with pytest.raises(ValidationError) as exc_info:
            validate_structural(valid_metadata, version=version)
        assert exc_info.value.rule == SpecRule.AXIS_ORDER
        assert exc_info.value.location == "multiscales[0].axes"


def test_the_deprecated_validators_check_the_rule_table():
    import warnings

    from ngff_zarr.structural_validation import (
        ValidateOptions,
        ValidationError,
        ValidationLevel,
        validate_plate,
        validate_well,
    )
    from ngff_zarr.v04.zarr_metadata import (
        Plate,
        PlateAcquisition,
        PlateColumn,
        PlateRow,
        PlateWell,
        Well,
        WellImage,
    )

    plate = Plate(
        columns=[PlateColumn(name="1")],
        rows=[PlateRow(name="A")],
        wells=[PlateWell(path="A/1", rowIndex=1, columnIndex=0)],
        acquisitions=[PlateAcquisition(id=0), PlateAcquisition(id=1)],
    )
    well = Well(images=[WellImage(path="0")])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        # The structural error of the deprecated API, as before the rule table.
        with pytest.raises(ValidationError, match="NGFF-PL-004") as plate_error:
            validate_plate(plate)
        assert plate_error.value.rule == SpecRule.PLATE_ROW_INDEX_CONSISTENCY
        assert plate_error.value.location == "plate.wells[0]"
        with pytest.raises(ValidationError, match="NGFF-WL-008") as well_error:
            validate_well(plate, well)
        assert well_error.value.rule == SpecRule.WELL_ACQUISITION_MISSING
        # A well rule with no structural counterpart carries no rule.
        repeated = Well(images=[WellImage(path="0", acquisition=0)] * 2)
        with pytest.raises(ValidationError, match="NGFF-WL-002") as well_error:
            validate_well(plate, repeated)
        assert well_error.value.rule is None
        schema_only = ValidateOptions(level=ValidationLevel.SCHEMA_ONLY)
        validate_plate(plate, schema_only)
        validate_well(plate, well, schema_only)
    with pytest.warns(DeprecationWarning, match="validate_plate is deprecated"):
        validate_plate(plate, schema_only)
