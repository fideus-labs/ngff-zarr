# SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC
# SPDX-License-Identifier: MIT
"""What is left of the structural validation: the two axis counts the
writers check because they do not run the JSON Schema.

Every rule is checked on the document by :func:`ngff_zarr.validate`: the
official JSON Schema, then the rule table (:mod:`ngff_zarr.rules`).
:func:`validate_structural`, :func:`validate_plate` and :func:`validate_well`
are deprecated: they check the rule table on a model object.
:class:`SpecRule`, :class:`ValidationLevel` and :class:`ValidateOptions` stay,
unchanged in signature, until the structural API is removed.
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

import re
import warnings
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

from ._supported_versions import NgffVersion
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
    """How much the deprecated :func:`validate_structural`,
    :func:`validate_plate` and :func:`validate_well` check. ``STRICT``, the
    default, checks the rule table; ``SCHEMA_ONLY`` checks nothing. New code
    validates group attributes with :func:`ngff_zarr.validate`, the JSON
    Schema then the rule table.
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


#: The structural rule each code of the rule table carries on, where one does.
_RULE_OF_CODE = {
    "axis-count": SpecRule.AXIS_COUNT,
    "axis-order": SpecRule.AXIS_ORDER,
    "NGFF-AX-001": SpecRule.AXIS_NAMES_UNIQUE,
    "NGFF-AX-002": SpecRule.AXIS_ORDER,
    "NGFF-AX-003": SpecRule.AXIS_TYPE,
    "NGFF-AX-004": SpecRule.AXIS_TYPE,
    "NGFF-AX-005": SpecRule.AXIS_ORDER,
    "NGFF-CT-003": SpecRule.GLOBAL_COORD_TRANSFORM_AFTER_PER_LEVEL,
    "NGFF-CT-004": SpecRule.SCALE_LENGTH_MISMATCH,
    "NGFF-CT-015": SpecRule.SCALE_LENGTH_MISMATCH,
    "NGFF-DS-001": SpecRule.DATASET_ORDER_HIGHEST_TO_LOWEST,
    "NGFF-OM-001": SpecRule.OMERO_CHANNEL_COLOR_FORMAT,
    "NGFF-OM-003": SpecRule.OMERO_CHANNEL_COLOR_FORMAT,
    "NZ-AX-001": SpecRule.AXIS_ORIENTATION_UNIQUE_AXIS,
    "NGFF-PL-004": SpecRule.PLATE_ROW_INDEX_CONSISTENCY,
    "NGFF-PL-005": SpecRule.PLATE_ROW_INDEX_CONSISTENCY,
    "NGFF-PL-006": SpecRule.PLATE_ROW_INDEX_CONSISTENCY,
    "NGFF-PL-032": SpecRule.PLATE_ROW_INDEX_CONSISTENCY,
    "NGFF-WL-008": SpecRule.WELL_ACQUISITION_MISSING,
    "NGFF-WL-009": SpecRule.WELL_ACQUISITION_MISSING,
}


class ValidationError(_ProblemsError):
    """Raised when a structural spec rule is violated.

    Carries the offending :class:`SpecRule`, a human-readable ``message``, and
    an optional ``location`` identifying the offending metadata node in
    dotted-segment (JSON-Pointer-style) form, e.g.
    ``multiscales[0].datasets[2].coordinateTransformations[0]``. Raised by
    the deprecated validators, it lists every rule of the table broken in
    ``problems``; ``rule`` is then the structural rule of the first of them
    that has one, or None.
    """

    def __init__(
        self,
        rule: SpecRule | None,
        message: str,
        location: str | None = None,
        problems: list[Problem] | None = None,
    ) -> None:
        self.rule = rule
        self.message = message
        self.location = location
        where = f"{location}: " if location else ""
        code = getattr(rule, "value", str(rule))
        super().__init__(problems or [Problem(code, where + message)])

    @classmethod
    def _of(cls, problems: list[Problem]) -> ValidationError:
        # ``rule`` and ``location`` come from the first problem with a
        # structural rule; each problem's message starts with the location of
        # its node.
        first = next((p for p in problems if p.code in _RULE_OF_CODE), None)
        found = first and re.match(r"(\S+): ", first.message)
        message = "\n".join(str(problem) for problem in problems)
        return cls(
            first and _RULE_OF_CODE[first.code],
            message,
            found[1] if found else None,
            problems,
        )

    def __str__(self) -> str:
        if self.rule is None:
            return self.message
        return f"Spec rule [{self.rule.value}] violated: {self.message}"


@contextmanager
def _structural_errors():
    """Raise the problems of the rule table as this module's
    :class:`ValidationError`, which callers of the deprecated validators
    catch."""
    try:
        yield
    except ValidationError:
        raise
    except _ProblemsError as error:
        raise ValidationError._of(error.problems) from error


def is_rfc3_axis_model_allowed(version: object | None = None) -> bool:
    """Whether ``version`` adopts the RFC-3 free-form axis model.

    Only OME-Zarr ``0.9.dev1`` does: the bundled 0.4, 0.5 and 0.6 ``axes``
    schemas all cap the axis count at 5, and the 0.4, 0.5 and 0.6 texts
    require 2 or 3 ``space`` axes. ``None`` applies the restrictions.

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
    if count < 2:
        raise ValidationError(
            SpecRule.AXIS_ORDER,
            f"OME-Zarr v0.4, v0.5 and v0.6 require 2 or 3 'space' axes; found {count}.",
            "multiscales[0].axes",
        )


def _deprecated(name: str, replacement: str) -> None:
    warnings.warn(
        f"{name} is deprecated; {replacement}", DeprecationWarning, stacklevel=3
    )


def _checks_nothing(options: ValidateOptions | None) -> bool:
    return options is not None and options.level == ValidationLevel.SCHEMA_ONLY


def validate_structural(
    metadata: Metadata,
    options: ValidateOptions | None = None,
    version: object | None = None,
) -> None:
    """Check ``metadata`` against the rule table (:mod:`ngff_zarr.rules`), as a
    writer does before writing it; ``SCHEMA_ONLY`` checks nothing.

    Deprecated: validate the group's attributes with :func:`ngff_zarr.validate`.

    :raises ValidationError: listing the rules it breaks.
    """
    _deprecated("validate_structural", "validate the attributes with validate()")
    if _checks_nothing(options):
        return
    from ._supported_versions import is_v06_version
    from .to_ngff_zarr import _multiscales_entry

    tag = getattr(version, "value", version) or getattr(metadata, "version", None)
    tag = "0.6" if is_v06_version(tag) else str(tag or NgffVersion.V04.value)
    # The axis counts the schema checks on read, then the rule table, in one
    # error.
    problems = []
    for check in (validate_axis_count, validate_spatial_axis_order):
        try:
            check(metadata, tag)
        except ValidationError as error:
            problems += error.problems
    try:
        _multiscales_entry(metadata, tag)
    except _ProblemsError as error:
        problems += error.problems
    if problems:
        raise ValidationError._of(problems)


def validate_plate(plate: Plate, options: ValidateOptions | None = None) -> None:
    """Check ``plate`` against the plate rules of the rule table;
    ``SCHEMA_ONLY`` checks nothing.

    Deprecated: validate the plate group's attributes with
    :func:`ngff_zarr.validate`.

    :raises ValidationError: listing the rules it breaks.
    """
    _deprecated("validate_plate", "validate the attributes with validate()")
    if _checks_nothing(options):
        return
    from .to_ngff_zarr import _remove_none_values
    from .validate import check_rules

    version = plate.version or NgffVersion.V04.value
    with _structural_errors():
        check_rules({"plate": _remove_none_values(asdict(plate))}, version)


def validate_well(
    plate: Plate, well: Well, options: ValidateOptions | None = None
) -> None:
    """Check ``well`` against the acquisitions of ``plate`` in the rule table;
    the plate's own rules are left to :func:`validate_plate`. ``SCHEMA_ONLY``
    checks nothing.

    Deprecated: a validated read checks each well against its plate.

    :raises ValidationError: listing the rules it breaks.
    """
    _deprecated("validate_well", "a validated read checks each well")
    if _checks_nothing(options):
        return
    from .to_ngff_zarr import _remove_none_values
    from .validate import rule_problems

    acquisitions = [asdict(a) for a in plate.acquisitions or []]
    document = {
        "plate": {"acquisitions": acquisitions},
        "well": _remove_none_values(asdict(well)),
    }
    version = plate.version or NgffVersion.V04.value
    problems = [
        problem
        for problem in rule_problems(document, version)
        if not problem.code.startswith("NGFF-PL-")
    ]
    if problems:
        raise ValidationError._of(problems)
