# SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC
# SPDX-License-Identifier: MIT
"""What is left of the structural validation: the HCS plate and well rules,
and the two axis counts the writers check because they do not run the JSON
Schema.

The image/multiscales rules are checked on the document by
:func:`ngff_zarr.validate`: the official JSON Schema, then the rule table
(:mod:`ngff_zarr.rules`). :func:`validate_structural`, :class:`SpecRule`,
:class:`ValidationLevel` and :class:`ValidateOptions` stay, unchanged in
signature, until the structural API is removed.
"""

# Canonical rule table (maintainers: keep in sync with SpecRule and the
# orchestrator's call order). Location strings use dotted-segment,
# JSON-Pointer-style intent, identifying the offending metadata node.
#
#   axis-count
#       axis count within 2..=5
#       e.g. multiscales[0].axes
#   axis-type
#       <=1 time axis and <=1 channel axis
#       e.g. multiscales[0].axes
#   axis-order
#       time before channel before space; 2 or 3 space axes
#       e.g. multiscales[0].axes[1]
#   axis-names-unique
#       no two axes share a name (RFC-3 rule 5)
#       e.g. multiscales[0].axes[2]
#   scale-length-mismatch
#       every scale/translation length == axis count (global + per-dataset)
#       e.g. multiscales[0].datasets[2].coordinateTransformations[0]
#   global-coord-transform-after-per-level
#       exactly one scale per dataset; a translation must follow its scale
#       e.g. multiscales[0].datasets[1].coordinateTransformations
#   dataset-order-highest-to-lowest
#       datasets ordered finest->coarsest (spatial scale must not decrease)
#       e.g. multiscales[0].datasets[2]
#   omero-channel-color-format
#       each OMERO channel color is exactly 6 hex digits
#       e.g. multiscales[0].omero.channels[0].color
#   axis-orientation-anatomical-type
#       each RFC 4 orientation type is "anatomical"; normative from 0.9.dev1
#       e.g. multiscales[0].axes
#   axis-orientation-on-non-space
#       orientation only on spatial axes (never time/channel); from 0.9.dev1
#       e.g. multiscales[0].axes
#   axis-orientation-unique-axis
#       one direction per anatomical axis (antonyms exclusive); from 0.9.dev1
#       e.g. multiscales[0].axes
#   zarr-format
#       a v0.5 entry implies a Zarr v3 store (a leaked zarr_format must be 3)
#       e.g. multiscales[0]
#   ome-namespace
#       a v0.5 entry must not retain a group-level ome/multiscales wrapper key
#       e.g. multiscales[0]
#   plate-row-index-consistency
#       each well's rowIndex/columnIndex matches the row/column named in its path
#       e.g. plate.wells[3]
#   well-acquisition-missing
#       each well image references an acquisition when the plate declares many
#       e.g. well.images[0].acquisition

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

from ._supported_versions import NgffVersion, is_v06_version
from .validate import Problem
from .validate import ValidationError as _ProblemsError

if TYPE_CHECKING:
    from .v04.zarr_metadata import Metadata, Plate, Well


class SpecRule(StrEnum):
    """Stable, kebab-case identifiers for the structural spec rules.

    Inheriting from :class:`str` makes the kebab-case identifier the member's
    value, so it can be compared and logged directly
    (``SpecRule.AXIS_COUNT == "axis-count"``) for stable assertions. Members
    are listed in canonical spec-MUST evaluation order.
    """

    AXIS_COUNT = "axis-count"
    AXIS_TYPE = "axis-type"
    AXIS_ORDER = "axis-order"
    AXIS_NAMES_UNIQUE = "axis-names-unique"
    SCALE_LENGTH_MISMATCH = "scale-length-mismatch"
    GLOBAL_COORD_TRANSFORM_AFTER_PER_LEVEL = "global-coord-transform-after-per-level"
    DATASET_ORDER_HIGHEST_TO_LOWEST = "dataset-order-highest-to-lowest"
    OMERO_CHANNEL_COLOR_FORMAT = "omero-channel-color-format"
    AXIS_ORIENTATION_ANATOMICAL_TYPE = "axis-orientation-anatomical-type"
    AXIS_ORIENTATION_ON_NON_SPACE = "axis-orientation-on-non-space"
    AXIS_ORIENTATION_UNIQUE_AXIS = "axis-orientation-unique-axis"
    ZARR_FORMAT = "zarr-format"
    OME_NAMESPACE = "ome-namespace"
    PLATE_ROW_INDEX_CONSISTENCY = "plate-row-index-consistency"
    WELL_ACQUISITION_MISSING = "well-acquisition-missing"


class ValidationLevel(StrEnum):
    """How much validation :func:`validate_structural` performs.

    ``STRICT`` is the default and runs every structural image/multiscales rule
    in this module. ``SCHEMA_ONLY`` skips them (schema validation is handled
    separately by :mod:`ngff_zarr.validate` on the raw attribute dict). Deep,
    store-reading checks (e.g. confirming each dataset array exists with the
    expected shape) are intentionally out of scope for both levels.
    """

    SCHEMA_ONLY = "schema_only"
    STRICT = "strict"


@dataclass
class ValidateOptions:
    """Options controlling structural validation.

    Attributes
    ----------
    level:
        Validation level to run. Defaults to :attr:`ValidationLevel.STRICT`.
    allow_unknown_fields:
        Whether unknown metadata fields are tolerated. Defaults to ``True`` to
        mirror the parser, which warns on (rather than rejects) unknown fields.
    """

    level: ValidationLevel = ValidationLevel.STRICT
    allow_unknown_fields: bool = True


class ValidationError(_ProblemsError):
    """Raised when a structural spec rule is violated.

    Carries the offending :class:`SpecRule`, a human-readable ``message``, and
    an optional ``location`` identifying the offending metadata node in
    dotted-segment (JSON-Pointer-style) form, e.g.
    ``multiscales[0].datasets[2].coordinateTransformations[0]``.
    """

    def __init__(
        self, rule: SpecRule, message: str, location: str | None = None
    ) -> None:
        self.rule = rule
        self.message = message
        self.location = location
        where = f"{location}: " if location else ""
        super().__init__([Problem(rule.value, where + message)])

    def __str__(self) -> str:
        return f"Spec rule [{self.rule.value}] violated: {self.message}"


#: The v0.6 ``axes`` schema is a ``oneOf``: either 2 or 3 ``space`` axes, or
#: two or more ``array`` axes. An RFC-5 array coordinate system takes the
#: second branch and declares no ``space`` axis at all (see
#: ``_takes_array_schema_branch``).
_MIN_ARRAY_AXES = 2


def _takes_array_schema_branch(axes: list, version: object | None) -> bool:
    """Whether ``axes`` satisfies the ``array`` arm of the v0.6 axes schema.

    Only v0.6 has that arm; the v0.4 and v0.5 schemas require 2 or 3 ``space``
    axes unconditionally, so the space-axis floor is not relaxed for them.
    """
    if not is_v06_version(version):
        return False
    return sum(1 for ax in axes if ax.type == "array") >= _MIN_ARRAY_AXES


def is_rfc3_axis_model_allowed(version: object | None = None) -> bool:
    """Whether ``version`` adopts the RFC-3 free-form axis model.

    Only OME-Zarr ``0.9.dev1`` does: the bundled 0.4, 0.5 and 0.6 ``axes``
    schemas all cap the axis count at 5, and require 2 or 3 ``space`` axes
    (0.6 excepted for an ``array`` coordinate system, see
    :func:`_takes_array_schema_branch`). ``None`` applies the restrictions.

    Compared by string equality: a dev release precedes its release, so
    ``packaging.version.parse("0.9.dev1")`` sorts below ``0.9`` and a ``>=``
    test against ``"0.9"`` is ``False``.
    """
    return version is not None and version == NgffVersion.V09dev1


def validate_axis_count(metadata: Metadata, version: object | None = None) -> None:
    """Validate that the axis count is within the v0.4-permitted range.

    OME-Zarr v0.4, v0.5 and v0.6 require between 2 and 5 axes, inclusive.
    Inert when ``version`` adopts RFC-3 (see
    :func:`is_rfc3_axis_model_allowed`).

    Raises
    ------
    ValidationError
        With :attr:`SpecRule.AXIS_COUNT` when ``len(metadata.axes)`` lies
        outside ``2..=5``; location ``multiscales[0].axes``.
    """
    if is_rfc3_axis_model_allowed(version):
        return
    count = len(metadata.axes)
    if not (2 <= count <= 5):
        raise ValidationError(
            SpecRule.AXIS_COUNT,
            f"OME-Zarr v0.4, v0.5 and v0.6 require between 2 and 5 axes,"
            f" inclusive; found {count}.",
            "multiscales[0].axes",
        )


def validate_spatial_axis_order(
    metadata: Metadata, version: object | None = None
) -> None:
    """Validate the count of spatial axes.

    The spec requires 2 or 3 ``space`` axes. Their names are free: the spec
    only recommends ordering them ``zyx``. Inert when ``version`` adopts RFC-3
    (see :func:`is_rfc3_axis_model_allowed`).

    At v0.6 the space-axis floor does not apply to an RFC-5 *array* coordinate
    system, which the schema's ``oneOf`` admits with no ``space`` axis at all
    (see :func:`_takes_array_schema_branch`).

    Raises
    ------
    ValidationError
        With :attr:`SpecRule.AXIS_ORDER` when there are not 2 or 3 ``space``
        axes.
    """
    if is_rfc3_axis_model_allowed(version):
        return
    space_indices = [i for i, ax in enumerate(metadata.axes) if ax.type == "space"]
    count = len(space_indices)
    if count > 3:
        raise ValidationError(
            SpecRule.AXIS_ORDER,
            f"OME-Zarr v0.4, v0.5 and v0.6 permit at most 3 'space' axes;"
            f" found {count}.",
            "multiscales[0].axes",
        )
    if count < 2 and not _takes_array_schema_branch(metadata.axes, version):
        raise ValidationError(
            SpecRule.AXIS_ORDER,
            f"OME-Zarr v0.4, v0.5 and v0.6 require 2 or 3 'space' axes; found {count}.",
            "multiscales[0].axes",
        )


def validate_well_acquisition(plate: Plate, well: Well) -> None:
    """Validate that well images reference an acquisition when required.

    When a plate declares more than one acquisition, every image in each of its
    wells must carry an ``acquisition`` reference so the field can be attributed
    to a specific acquisition. Plates with zero or one acquisition impose no
    such requirement, so this rule is a no-op for them. The first image missing
    its reference, scanned in order, is reported.

    Raises
    ------
    ValidationError
        With :attr:`SpecRule.WELL_ACQUISITION_MISSING` for the first
        :class:`~ngff_zarr.v04.zarr_metadata.WellImage` whose ``acquisition`` is
        ``None`` while the plate declares multiple acquisitions; location
        ``well.images[i].acquisition``.
    """
    acquisitions = plate.acquisitions
    if acquisitions is None or len(acquisitions) <= 1:
        return
    for i, image in enumerate(well.images):
        if image.acquisition is None:
            raise ValidationError(
                SpecRule.WELL_ACQUISITION_MISSING,
                f"Plate declares {len(acquisitions)} acquisitions, so well "
                f"image {i} must reference one via 'acquisition'.",
                f"well.images[{i}].acquisition",
            )


def validate_structural(
    metadata: Metadata,
    options: ValidateOptions | None = None,
    version: object | None = None,
) -> None:
    """Run no rule: every image/multiscales rule is now checked on the
    document by :func:`ngff_zarr.validate`, the JSON Schema then the rule
    table (:mod:`ngff_zarr.rules`). Kept, with its signature, until the
    structural API is removed; the HCS rules stay in :func:`validate_plate`
    and :func:`validate_well`."""


def validate_plate(plate: Plate, options: ValidateOptions | None = None) -> None:
    """Run no rule: the plate rules are checked on the plate document by
    :func:`ngff_zarr.validate`, in the rule table (:mod:`ngff_zarr.rules`).
    Kept, with its signature, until the structural API is removed."""


def validate_well(
    plate: Plate, well: Well, options: ValidateOptions | None = None
) -> None:
    """Run the structural HCS well rules in canonical spec order.

    Validates a single :class:`~ngff_zarr.v04.zarr_metadata.Well` in the context
    of its parent :class:`~ngff_zarr.v04.zarr_metadata.Plate` -- the plate's
    acquisition declarations govern whether each well image must reference an
    acquisition. Fail-fast, like :func:`validate_structural` and
    :func:`validate_plate`.

    The rules run in this order:

    1. :func:`validate_well_acquisition`

    Parameters
    ----------
    plate:
        The parsed plate metadata that owns ``well``; supplies the acquisition
        context the well rules consult.
    well:
        The parsed well metadata to validate.
    options:
        Validation options. Defaults to :class:`ValidateOptions`, i.e.
        :attr:`ValidationLevel.STRICT`. Under
        :attr:`ValidationLevel.SCHEMA_ONLY` this function returns immediately
        without running any structural rule -- shape/schema validation is the
        separate concern of :mod:`ngff_zarr.validate`, which checks the raw
        attribute dict.

    Raises
    ------
    ValidationError
        For the first structural well rule violated, carrying the offending
        :class:`SpecRule` and ``location``. Never raised under
        :attr:`ValidationLevel.SCHEMA_ONLY`, which runs no structural rule.
    """
    if options is None:
        options = ValidateOptions()
    if options.level == ValidationLevel.SCHEMA_ONLY:
        return
    validate_well_acquisition(plate, well)
