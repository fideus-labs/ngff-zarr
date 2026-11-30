# SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC
# SPDX-License-Identifier: MIT
"""The rule table, ngff_zarr/rules.json, which both ports read."""

import pytest
from ngff_zarr.rules import RULES
from ngff_zarr.validate import (
    document_version,
    group_problems,
    schema_problems,
    well_problems,
)

EXAMPLES = [
    (code, example)
    for code, rule in sorted(RULES.items())
    for example in rule["examples"]
]


@pytest.mark.parametrize(("code", "example"), EXAMPLES)
def test_a_rule_fires_on_its_examples(code, example):
    version = document_version(example)
    assert schema_problems(example, version) == [], "an example must pass the schema"
    assert code in {problem.code for problem in group_problems(example, version)}


VALID = [
    (code, example)
    for code, rule in sorted(RULES.items())
    for example in rule.get("valid", [])
]


@pytest.mark.parametrize(("code", "example"), VALID)
def test_a_rule_keeps_quiet_on_its_valid_examples(code, example):
    assert group_problems(example, document_version(example)) == []


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("coordinateSystems", None),
        ("coordinateSystems", [{}]),
        ("coordinateSystems", [None]),
        ("coordinateTransformations", None),
        ("coordinateTransformations", [None]),
        ("coordinateTransformations", [{"type": "sequence", "transformations": None}]),
        (
            "coordinateTransformations",
            [{"type": "identity", "input": {"name": []}, "output": {"path": ["a"]}}],
        ),
        (
            "coordinateTransformations",
            [{"type": [0], "input": {"name": "a"}, "output": {"name": "b"}}],
        ),
        ("datasets", None),
        ("datasets", [None]),
    ],
)
def test_what_the_schema_leaves_open_does_not_break_the_rules(key, value):
    # ``ome`` is open to properties the schema does not define; the rules check
    # only what has the shape they expect, and still report the scene's finding.
    example = RULES["NGFF-CT-015"]["examples"][0]
    attributes = {"ome": {**example["ome"], key: value}}
    assert schema_problems(attributes, "0.6") == []
    assert [problem.code for problem in group_problems(attributes, "0.6")] == [
        "NGFF-CT-015"
    ]


def test_a_well_check_leaves_the_plate_rules_to_the_plate():
    # Both acquisitions share id 0, a plate rule (NGFF-PL-001) the well check
    # does not report again.
    plate = {"plate": {"acquisitions": [{"id": 0}, {"id": 0}]}}
    well = {"well": {"version": "0.4", "images": [{"path": "0", "acquisition": 0}]}}
    assert well_problems(well, plate, "0.4") == []


def test_an_empty_matrix_is_the_one_its_path_names():
    example = RULES["NGFF-CT-030"]["examples"][0]
    (transform,) = example["ome"]["scene"]["coordinateTransformations"]
    transform = {**transform, "rotation": [], "path": "matrices/r"}
    scene = {**example["ome"]["scene"], "coordinateTransformations": [transform]}
    attributes = {"ome": {**example["ome"], "scene": scene}}
    assert group_problems(attributes, "0.6") == []


@pytest.mark.parametrize(
    ("attributes", "version"),
    [({"series": 42}, "0.4"), ({"ome": {"version": "0.5", "series": 42}}, "0.5")],
)
def test_series_metadata_is_checked_against_its_schema(attributes, version):
    assert schema_problems(attributes, version)


@pytest.mark.parametrize("model", ["plate", "scene"])
def test_a_group_read_as_a_kind_is_checked_against_its_schema(model):
    attributes = {"ome": {"version": "0.6"}}
    assert schema_problems(attributes, "0.6") == []
    assert schema_problems(attributes, "0.6", model=model)


@pytest.mark.parametrize("model", ["image", "label", "plate", "well"])
def test_a_0_4_group_read_as_a_kind_holds_its_metadata(model):
    assert schema_problems({}, "0.4", model=model)


def test_a_kind_its_version_does_not_define_is_a_problem():
    assert schema_problems({"ome": {"version": "0.5"}}, "0.5", model="scene")


def test_a_message_quotes_a_name_the_way_python_repr_does():
    from ngff_zarr.rules import rule_problems as findings

    axes = [{"name": "a\nb", "type": "space"}] * 2
    document = {
        "ome": {"version": "0.5", "multiscales": [{"axes": axes, "datasets": []}]}
    }
    assert findings(document, "0.5")[0][1] == (
        "multiscales[0].axes: the axis name 'a\\nb' is repeated"
    )
