# SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC
# SPDX-License-Identifier: MIT
"""The oztest dingus (https://github.com/German-BioImaging/oztest).

``ngff-zarr-oztest <path>`` answers a ``parse_attributes`` case when ``path``
is a file of group attributes, and a ``validate_zarr`` case when it is an
OME-Zarr hierarchy, read with validation on. It prints
``{"validity": "valid" | "invalid", ...}``. A crash exits with a nonzero
status, which oztest reports as an error.
"""

import json
import sys
import warnings
from pathlib import Path


def validate_zarr(path) -> dict:
    """The oztest answer for the hierarchy at ``path``."""
    from jsonschema import ValidationError as SchemaError

    from . import from_hcs_zarr, from_ome_zarr
    from .structural_validation import ValidationError as StructuralError

    store = Path(path)
    if (store / "zarr.json").exists():
        attributes = json.loads((store / "zarr.json").read_text()).get("attributes", {})
    else:
        attributes = json.loads((store / ".zattrs").read_text())
    ome = attributes.get("ome", attributes)
    if "well" in ome:
        message = "ngff-zarr reads a well through its plate"
        return {"validity": "invalid", "xfail": True, "message": message}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if "plate" in ome:
                plate = from_hcs_zarr(store, validate=True)
                for well in plate.wells:
                    found = plate.get_well_by_indices(well.rowIndex, well.columnIndex)
                    for index in range(len(found.images) if found else 0):
                        found.get_image(index)
            else:
                kind = "scene" if "scene" in ome else "multiscales"
                from_ome_zarr(store, validate=True, kind=kind)
    except (ValueError, SchemaError, StructuralError) as error:
        return {"validity": "invalid", "message": str(error)}
    return {"validity": "valid"}


def parse_attributes(path) -> dict:
    """The oztest answer for the group attributes in the file at ``path``."""
    from .validate import document_version, group_problems

    attributes = json.loads(Path(path).read_text())
    if not isinstance(attributes, dict):
        return {"validity": "invalid", "message": "the attributes are not an object"}
    try:
        problems = group_problems(attributes, document_version(attributes))
    except ValueError as error:
        return {"validity": "invalid", "message": str(error)}
    if problems:
        return {"validity": "invalid", "message": "\n".join(map(str, problems))}
    return {"validity": "valid"}


def main() -> None:
    path = Path(sys.argv[-1])
    answer = parse_attributes(path) if path.is_file() else validate_zarr(path)
    print(json.dumps(answer))
