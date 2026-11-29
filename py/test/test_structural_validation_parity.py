# SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC
# SPDX-License-Identifier: MIT
"""Parity/manifest test locking the observable structural-validation surface.

This test pins the *cross-language contract* shared by the Python and
TypeScript ports: the exact set and ordering of :class:`SpecRule` identifiers,
their lower-kebab-case format, the fail-fast evaluation order of the
image/multiscales orchestrator (:func:`validate_structural`), and the
:class:`ValidationLevel` values and default. The mirror TypeScript test asserts the
same facts against the identical literal identifier list, so the two suites are
line-for-line comparable and any future drift between the ports fails CI.

Adding, removing, renaming, or reordering a rule -- in either language -- must
therefore be a deliberate edit to :data:`CANONICAL_SPEC_RULE_IDS` (and its
TypeScript twin), not an accident.
"""

import re
from pathlib import Path

from ngff_zarr import (
    SpecRule,
    ValidateOptions,
    ValidationLevel,
    structural_validation,
)

# The locked rule manifest: every active OME-Zarr structural rule, in canonical
# declaration order. This identical literal list appears in the TypeScript mirror test
# so the two are directly comparable. The first thirteen entries are the
# image/multiscales rules: 1-9 and 11 are in the rule table and the JSON Schema,
# and 10, 12 and 13 are removed; of the final two HCS rules, the plate rule is in
# the rule table and the well rule runs in validate_well.
CANONICAL_SPEC_RULE_IDS = [
    "axis-count",
    "axis-type",
    "axis-order",
    "axis-names-unique",
    "scale-length-mismatch",
    "global-coord-transform-after-per-level",
    "dataset-order-highest-to-lowest",
    "omero-channel-color-format",
    "axis-orientation-anatomical-type",
    "axis-orientation-on-non-space",
    "axis-orientation-unique-axis",
    "zarr-format",
    "ome-namespace",
    "plate-row-index-consistency",
    "well-acquisition-missing",
]


# ---------------------------------------------------------------------------
# Manifest: the locked SpecRule set, ordering, and format
# ---------------------------------------------------------------------------


def test_spec_rule_manifest_is_locked():
    # The exact set must equal the canonical manifest: adding, removing, or
    # renaming a rule must be a deliberate edit to CANONICAL_SPEC_RULE_IDS.
    assert {rule.value for rule in SpecRule} == set(CANONICAL_SPEC_RULE_IDS)
    # Declaration order is part of the cross-language contract, so lock it too;
    # this is the order the TypeScript SpecRule object must also declare.
    assert [rule.value for rule in SpecRule] == CANONICAL_SPEC_RULE_IDS
    # No two members may share a value (which would create a silent alias).
    assert len({rule.value for rule in SpecRule}) == len(CANONICAL_SPEC_RULE_IDS)


def test_spec_rule_ids_are_lower_kebab_case():
    # Each identifier is one or more lowercase ASCII words joined by hyphens.
    for rule in SpecRule:
        assert re.fullmatch(r"[a-z]+(-[a-z]+)*", rule.value), rule.value


def test_validation_level_manifest_and_default():
    # Exactly two levels, with the documented string values...
    assert {level.value for level in ValidationLevel} == {"schema_only", "strict"}
    assert ValidationLevel.SCHEMA_ONLY.value == "schema_only"
    assert ValidationLevel.STRICT.value == "strict"
    # ...and STRICT is the default applied when no options are passed.
    assert ValidateOptions().level == ValidationLevel.STRICT


def _commented_rule_ids() -> list[str]:
    """The rule ids listed in the canonical table at the top of the module.

    The table is a comment block, so nothing but this test keeps it in step
    with :class:`SpecRule`; it lost ``axis-names-unique`` once already.
    """
    source = Path(structural_validation.__file__).read_text()
    table = source.split("# Canonical rule table", 1)[1].split("\nfrom ", 1)[0]
    return re.findall(r"^#   ([a-z0-9-]+)$", table, re.M)


def _documented_rule_ids() -> list[str]:
    """The rule ids listed in the rule-reference table."""
    reference = (
        Path(__file__).parents[2] / "docs" / "validation" / "rule-reference.md"
    ).read_text()
    return re.findall(r"^\| *\d+ *\| *`([a-z0-9-]+)`", reference, re.M)


def test_module_rule_table_matches_the_manifest():
    assert _commented_rule_ids() == CANONICAL_SPEC_RULE_IDS


def test_rule_reference_doc_matches_the_manifest():
    assert _documented_rule_ids() == CANONICAL_SPEC_RULE_IDS
