# SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC
# SPDX-License-Identifier: MIT
"""The rules of the OME-Zarr specification that ngff-zarr checks beyond the
official JSON Schemas.

``rules.json`` lists each rule once: its code, the versions whose text states
it, where the specification states it, and documents that break it, which the
tests of both ports check. The TypeScript port reads the same file. The checks
run on a document the JSON Schema accepted, so they rely on the shapes the
schema enforces.
"""

import json
import re
from collections.abc import Iterator
from itertools import pairwise

import numpy as np
from importlib_resources import files

RULES = {
    rule["code"]: rule
    for rule in json.loads(files("ngff_zarr").joinpath("rules.json").read_text())
}

#: How far a stored rotation may be from orthonormal, per matrix entry.
ROTATION_TOLERANCE = 1e-5

#: A broken rule: its code and what breaks it.
Finding = tuple[str, str]


def rule_problems(attributes: dict, version: str) -> list[Finding]:
    """The rules that the OME-Zarr Metadata in ``attributes`` breaks at
    ``version``."""
    ome = attributes.get("ome", attributes)
    return [
        (code, message)
        for findings in (
            _axis_findings(ome),
            _dataset_findings(ome),
            _dataset_transform_findings(ome),
            _omero_findings(ome),
            _image_label_findings(ome),
            _plate_findings(ome),
            _well_findings(ome),
            _unique_field_findings(ome),
            _labels_findings(ome),
            _system_findings(ome),
            _multiscale_transform_findings(ome),
            _array_findings(ome),
            _transformation_findings(ome),
        )
        for code, message in findings
        if version in RULES[code]["versions"]
    ]


def _records(value: object) -> list[dict]:
    """The JSON objects in a list, and nothing for any other value: the schema
    leaves parts of a document open, which may hold anything."""
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict)]


def _length(value: object) -> int | None:
    """The length of a list, or None for any other value."""
    return len(value) if isinstance(value, list) else None


def _number(value: object) -> bool:
    """Whether ``value`` is a JSON number."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _integral(value: object) -> bool:
    """Whether ``value`` is a JSON integer, which includes a number such as
    0.0."""
    return _number(value) and float(value).is_integer()


def _axis_index(value: object) -> bool:
    """Whether ``value`` is a zero-based axis index."""
    return _integral(value) and value >= 0


def _systems(document: dict) -> dict[str, dict]:
    return {
        system["name"]: system
        for system in _records(document.get("coordinateSystems"))
        if isinstance(system.get("name"), str)
    }


def _system(reference, systems: dict[str, dict]) -> dict | None:
    """The coordinate system a reference names in the same document, or None
    when it points elsewhere or names none."""
    if not isinstance(reference, dict) or _has_path(reference):
        return None
    name = reference.get("name")
    return systems.get(name) if isinstance(name, str) else None


def _has_path(reference: dict) -> bool:
    """Whether a coordinate system reference names a path: one that is not
    omitted, null or empty."""
    return reference.get("path") not in (None, "")


def _axis_count(reference, systems: dict[str, dict]) -> int | None:
    """The axis count of the coordinate system a reference names in the same
    document, or None when it points elsewhere."""
    system = _system(reference, systems)
    return None if system is None else _length(system.get("axes"))


#: The order axes take by type; any other type takes the channel's place.
_TYPE_RANK = {"time": 0, "channel": 1, "space": 2}


def _axis_lists(ome: dict) -> Iterator[tuple[str, list[dict], bool]]:
    """Each list of axes in a document, where it is, and whether it belongs to
    a multiscales entry, whose axes the spec constrains further."""
    for m, entry in enumerate(_records(ome.get("multiscales"))):
        if "axes" in entry:
            yield f"multiscales[{m}].axes", _records(entry["axes"]), True
        for s, system in enumerate(_records(entry.get("coordinateSystems"))):
            where = f"multiscales[{m}].coordinateSystems[{s}].axes"
            yield where, _records(system.get("axes")), True
    for prefix, document in (("scene.", ome.get("scene")), ("", ome)):
        if isinstance(document, dict):
            for s, system in enumerate(_records(document.get("coordinateSystems"))):
                where = f"{prefix}coordinateSystems[{s}].axes"
                yield where, _records(system.get("axes")), False


def _axis_findings(ome: dict) -> Iterator[Finding]:
    """Check the names of every list of axes, and the types and order of the
    axes of each multiscales entry."""
    for where, axes, multiscale in _axis_lists(ome):
        names = [axis.get("name") for axis in axes]
        repeated = [name for i, name in enumerate(names) if name in names[:i]]
        if repeated:
            yield "NGFF-AX-001", f"{where}: the axis name {repeated[0]!r} is repeated"
        # An orientation value reads "a-to-b"; its inverse is "b-to-a".
        orientations = [
            frozenset(value.split("-to-"))
            for axis in axes
            if isinstance(axis.get("orientation"), dict)
            and isinstance(value := axis["orientation"].get("value"), str)
        ]
        if len(set(orientations)) < len(orientations):
            message = f"{where}: an orientation or its inverse appears twice"
            yield "NZ-AX-001", message
        if not multiscale:
            continue
        types = [axis.get("type") for axis in axes]
        # Up to 0.5 the schema counts the space axes; the 0.6 schema also
        # admits a system of array axes only, which the text forbids here.
        if not 2 <= types.count("space") <= 3:
            message = f"{where}: {types.count('space')} axes are of type space"
            yield "NGFF-AX-002", message
        if types.count("time") > 1:
            yield "NGFF-AX-003", f"{where}: {types.count('time')} axes are of type time"
        others = [t for t in types if t not in ("space", "time")]
        if len(others) > 1:
            message = f"{where}: {len(others)} axes are of type channel or custom"
            yield "NGFF-AX-004", message
        ranks = [_TYPE_RANK.get(t, 1) if isinstance(t, str) else 1 for t in types]
        if ranks != sorted(ranks):
            message = (
                f"{where}: the axes are not ordered time, channel or custom, space"
            )
            yield "NGFF-AX-005", message


def _entry_axes(entry: dict) -> list[dict] | None:
    """The axes of a multiscales entry: its own up to 0.5, and from 0.6 those
    of the coordinate system its datasets map to. None when that system is
    not declared."""
    if "axes" in entry:
        return _records(entry["axes"])
    for dataset in _records(entry.get("datasets")):
        for transform in _records(dataset.get("coordinateTransformations")):
            system = _system(transform.get("output"), _systems(entry))
            return None if system is None else _records(system.get("axes"))
    return None


def _entry_axis_counts(entry: dict) -> list[tuple[str, int]]:
    """Each list of axes the arrays of a multiscales entry match in length,
    and what it is: the entry's own axes up to 0.5, and from 0.6 every
    coordinate system of the entry."""
    if "axes" in entry:
        return [("axes", len(_records(entry["axes"])))]
    return [
        (f"axes of {system.get('name')!r}", len(_records(system.get("axes"))))
        for system in _records(entry.get("coordinateSystems"))
    ]


def _first_scale(transforms: list[dict]) -> list | None:
    """The vector of the first scale in ``transforms``, sequences included."""
    for transform in transforms:
        if transform.get("type") == "sequence":
            scale = _first_scale(_records(transform.get("transformations")))
        elif transform.get("type") == "scale":
            scale = transform.get("scale")
        else:
            continue
        if isinstance(scale, list):
            return scale
    return None


def _magnitudes(vector: list | None) -> list | None:
    """The absolute value of each number of ``vector``."""
    if vector is None:
        return None
    return [abs(v) if isinstance(v, (int, float)) else v for v in vector]


def _steps(transform: dict) -> list:
    """The types of the steps of a sequence."""
    return [step.get("type") for step in _records(transform.get("transformations"))]


def _dataset_transform_findings(ome: dict) -> Iterator[Finding]:
    """Check the transformation of each dataset of each multiscales entry, as
    the text from 0.6 restricts it: its type, the array it takes and the
    coordinate system it gives."""
    for m, entry in enumerate(_records(ome.get("multiscales"))):
        systems = _systems(entry)
        for d, dataset in enumerate(_records(entry.get("datasets"))):
            transforms = _records(dataset.get("coordinateTransformations"))
            for i, transform in enumerate(transforms):
                where = f"multiscales[{m}].datasets[{d}].coordinateTransformations[{i}]"
                kind = transform.get("type")
                if not (
                    kind in ("scale", "identity")
                    or (
                        kind == "sequence"
                        and _steps(transform) == ["scale", "translation"]
                    )
                ):
                    message = f"{where}: a dataset takes a scale, an identity or a scale then a translation, not this {kind}"
                    yield "NGFF-CT-005", message
                source, target = transform.get("input"), transform.get("output")
                if isinstance(source, dict) and source.get("path") != dataset.get(
                    "path"
                ):
                    message = f"{where}: the input path {source.get('path')!r} is not the dataset path {dataset.get('path')!r}"
                    yield "NGFF-CT-006", message
                if isinstance(target, dict) and _system(target, systems) is None:
                    message = f"{where}: the output names no coordinate system of the entry: {target.get('name')!r}"
                    yield "NGFF-CT-007", message


def _dataset_findings(ome: dict) -> Iterator[Finding]:
    """Check the scale and translation of each dataset of each multiscales
    entry, and the order of its datasets."""
    for m, entry in enumerate(_records(ome.get("multiscales"))):
        axes = _entry_axes(entry)
        datasets = _records(entry.get("datasets"))
        levels = [("", entry)] + [
            (f"datasets[{d}].", dataset) for d, dataset in enumerate(datasets)
        ]
        for prefix, level in levels:
            where = f"multiscales[{m}].{prefix}coordinateTransformations"
            transforms = _records(level.get("coordinateTransformations"))
            for transform in transforms:
                kind = transform.get("type")
                vector = (
                    transform.get(kind) if kind in ("scale", "translation") else None
                )
                if (
                    axes is not None
                    and isinstance(vector, list)
                    and len(vector) != len(axes)
                ):
                    message = f"{where}: {kind} gives {len(vector)} values for {len(axes)} axes"
                    yield "NGFF-CT-004", message
            kinds = [transform.get("type") for transform in transforms]
            if (
                "translation" in kinds
                and "scale" in kinds[kinds.index("translation") :]
            ):
                yield (
                    "NGFF-CT-003",
                    f"{where}: a translation is listed before the scale",
                )
        # The text orders the arrays by size. A reader adds their headers; the
        # writers' documents have none, and the magnitudes of their scales
        # stand in, the inverse order: a scale may be negative.
        space = [i for i, axis in enumerate(axes or []) if axis.get("type") == "space"]
        headers = [_header(d) for d in datasets]
        if headers and all(headers):
            sizes = [[-n for n in h["shape"]] for h in headers]
        else:
            sizes = [
                _magnitudes(_first_scale(_records(d.get("coordinateTransformations"))))
                for d in datasets
            ]
        for d, (finer, coarser) in enumerate(pairwise(sizes), start=1):
            if (
                finer
                and coarser
                and any(
                    i < min(len(finer), len(coarser)) and coarser[i] < finer[i]
                    for i in space
                )
            ):
                message = f"multiscales[{m}].datasets[{d}]: a spatial axis is finer than in the dataset before"
                yield "NGFF-DS-001", message


def _array_findings(ome: dict) -> Iterator[Finding]:
    """Check the array each dataset of each multiscales entry names, where the
    reader added its header under ``array``: that there is one, its dimensions
    against the axes and the other datasets', its dimension names, and a
    label's data type."""
    label = "image-label" in ome
    for m, entry in enumerate(_records(ome.get("multiscales"))):
        counts = _entry_axis_counts(entry)
        names = [axis.get("name") for axis in _records(entry.get("axes"))]
        first = None
        for d, dataset in enumerate(_records(entry.get("datasets"))):
            if "array" not in dataset:
                continue
            where = f"multiscales[{m}].datasets[{d}]"
            header = _header(dataset)
            if dataset["array"] is None:
                message = f"{where}: the path {dataset.get('path')!r} names no array"
                yield "NGFF-DS-004", message
            if header is None:
                continue
            ndim, dtype = len(header["shape"]), header["data_type"]
            for axes, count in counts:
                if ndim != count:
                    message = f"{where}: the array has {ndim} dimensions for the {count} {axes}"
                    yield "NGFF-DS-005", message
            if "dimension_names" in header:
                dimension_names = header["dimension_names"]
                if dimension_names is None:
                    message = f"{where}: the array declares no dimension_names"
                    yield "NGFF-AX-007", message
                elif not (
                    isinstance(dimension_names, (list, tuple))
                    and list(dimension_names) == names
                ):
                    message = f"{where}: the array's dimension_names {dimension_names!r} are not the axis names {names}"
                    yield "NGFF-AX-008", message
            if label and not re.fullmatch(r"u?int\d+", dtype):
                message = f"{where}: the label array holds {dtype}, not integers"
                yield "NGFF-LB-003", message
            if first is None:
                first = (ndim, dtype)
                continue
            if ndim != first[0]:
                message = (
                    f"{where}: the array has {ndim} dimensions, the first {first[0]}"
                )
                yield "NGFF-DS-002", message
            if dtype != first[1]:
                message = f"{where}: the array holds {dtype}, the first {first[1]}"
                yield "NGFF-DS-008", message


def _header(dataset: dict) -> dict | None:
    """The array header a reader added to ``dataset``, when it has one."""
    header = dataset.get("array")
    if (
        isinstance(header, dict)
        and isinstance(header.get("shape"), list)
        and isinstance(header.get("data_type"), str)
    ):
        return header
    return None


def _omero_findings(ome: dict) -> Iterator[Finding]:
    """Check the color and the window of each OMERO channel."""
    omero = ome.get("omero")
    channels = _records(omero.get("channels")) if isinstance(omero, dict) else []
    for c, channel in enumerate(channels):
        where = f"omero.channels[{c}]"
        color = channel.get("color")
        if "color" not in channel:
            yield "NGFF-OM-003", f"{where}: the channel has no color"
        elif not (isinstance(color, str) and re.fullmatch(r"[0-9A-Fa-f]{6}", color)):
            yield (
                "NGFF-OM-001",
                f"{where}: the color {color!r} is not 6 hexadecimal digits",
            )
        if "window" not in channel:
            yield "NGFF-OM-004", f"{where}: the channel has no window"


def _image_label_findings(ome: dict) -> Iterator[Finding]:
    """Check that a label image is a multiscale image, and the label value of
    each of its colors."""
    image_label = ome.get("image-label")
    if "image-label" in ome and "multiscales" not in ome:
        yield "NGFF-IL-001", "image-label: the label image has no multiscales"
    colors = (
        _records(image_label.get("colors")) if isinstance(image_label, dict) else []
    )
    for c, color in enumerate(colors):
        if "label-value" in color and not _integral(color["label-value"]):
            message = f"image-label.colors[{c}]: the label-value {color['label-value']!r} is not an integer"
            yield "NGFF-IL-007", message


def _plate_findings(ome: dict) -> Iterator[Finding]:
    """Check that each well of a plate names a declared row and column, and
    that its path and its indices name the same well."""
    plate = ome.get("plate")
    if not isinstance(plate, dict):
        return
    rows = [row.get("name") for row in _records(plate.get("rows"))]
    columns = [column.get("name") for column in _records(plate.get("columns"))]
    for w, well in enumerate(_records(plate.get("wells"))):
        where = f"plate.wells[{w}]"
        row, column = well.get("rowIndex"), well.get("columnIndex")
        indexed = True
        for code, index, names, field in (
            ("NGFF-PL-004", row, rows, "rowIndex"),
            ("NGFF-PL-005", column, columns, "columnIndex"),
        ):
            if not (_integral(index) and 0 <= index < len(names)):
                indexed = False
                yield code, f"{where}: {field} {index!r} is not an index of the plate"
        path = well.get("path")
        parts = path.split("/") if isinstance(path, str) else []
        if len(parts) != 2 or parts[0] not in rows or parts[1] not in columns:
            message = (
                f"{where}: the path {path!r} is not a row name, '/', a column name"
            )
            yield "NGFF-PL-032", message
        elif indexed and (rows.index(parts[0]), columns.index(parts[1])) != (
            row,
            column,
        ):
            message = f"{where}: the path {path!r} and its indices name different wells"
            yield "NGFF-PL-006", message


def _system_findings(ome: dict) -> Iterator[Finding]:
    """Check that the coordinate systems of each list carry unique names."""
    lists = [
        (f"multiscales[{m}].", e)
        for m, e in enumerate(_records(ome.get("multiscales")))
    ]
    lists += [("scene.", ome.get("scene")), ("", ome)]
    for prefix, document in lists:
        if not isinstance(document, dict):
            continue
        names = [
            system.get("name") for system in _records(document.get("coordinateSystems"))
        ]
        repeated = [name for i, name in enumerate(names) if name in names[:i]]
        if repeated:
            message = f"{prefix}coordinateSystems: the name {repeated[0]!r} is repeated"
            yield "NGFF-CS-003", message


#: The transformations a multiscales entry may apply to a system of its labels.
_LABEL_TRANSFORMS = ("identity", "scale", "translation")


def _label_transform(transform: dict) -> bool:
    """Whether ``transform`` may map an image to one of its labels: the
    multiscales text allows the three simple types, the labels text also a
    sequence of a scale and a translation."""
    if transform.get("type") == "sequence":
        return _steps(transform) == ["scale", "translation"]
    return transform.get("type") in _LABEL_TRANSFORMS


def _multiscale_transform_findings(ome: dict) -> Iterator[Finding]:
    """Check that the datasets of each multiscales entry map to one coordinate
    system, the intrinsic one, and that each transformation of the entry from
    it joins a system of the entry or of one of its labels."""
    for m, entry in enumerate(_records(ome.get("multiscales"))):
        if "coordinateSystems" not in entry:
            continue
        outputs = []
        for dataset in _records(entry.get("datasets")):
            for transform in _records(dataset.get("coordinateTransformations"))[:1]:
                output = transform.get("output")
                outputs.append(output.get("name") if isinstance(output, dict) else None)
        if len(set(outputs)) > 1:
            message = f"multiscales[{m}].datasets: the datasets map to the coordinate systems {sorted(set(map(str, outputs)))}"
            yield "NGFF-CT-010", message
        intrinsic = outputs[0] if outputs else None
        systems = _systems(entry)
        for i, transform in enumerate(_records(entry.get("coordinateTransformations"))):
            where = f"multiscales[{m}].coordinateTransformations[{i}]"
            ends = [transform.get(side) for side in ("input", "output")]
            ends = [end if isinstance(end, dict) else {} for end in ends]
            own = [not _has_path(end) and end.get("name") == intrinsic for end in ends]
            if not any(own):
                message = f"{where}: neither end is the intrinsic coordinate system {intrinsic!r}"
                yield "NGFF-CT-012", message
                continue
            other = ends[1] if own[0] else ends[0]
            if _has_path(other):
                # The labels group may hold intermediate groups above an image.
                parts = str(other["path"]).split("/")
                if (
                    len(parts) < 2
                    or parts[0] != "labels"
                    or any(part in ("", ".", "..") for part in parts[1:])
                ):
                    message = f"{where}: the path {other['path']!r} names no labels group of the image"
                    yield "NGFF-CT-013", message
                else:
                    if not _label_transform(transform):
                        message = f"{where}: a {transform.get('type')} maps to a labels group, which takes an identity, scale, translation or scale then translation"
                        yield "NGFF-CT-014", message
                    yield from _label_system_findings(where, other, ome)
            elif _system(other, systems) is None:
                message = f"{where}: the entry declares no coordinate system {other.get('name')!r}"
                yield "NGFF-CT-013", message


def _label_system_findings(where: str, reference: dict, ome: dict) -> Iterator[Finding]:
    """Check that a reference into a labels group names a coordinate system of
    the label image there, where the reader added under ``label_systems`` the
    names each label image declares (None where the path names no image)."""
    label_systems = ome.get("label_systems")
    path = str(reference["path"])
    if not isinstance(label_systems, dict) or path not in label_systems:
        return
    names = label_systems[path]
    if names is None:
        yield "NGFF-CT-013", f"{where}: the path {path!r} names no label image"
    elif isinstance(names, list) and reference.get("name") not in names:
        message = f"{where}: the label image at {path!r} declares no coordinate system {reference.get('name')!r}"
        yield "NGFF-CT-013", message


def _unique_field_findings(ome: dict) -> Iterator[Finding]:
    """Check that a field names each member of a plate or well list once:
    acquisition ids, column and row names, field paths."""
    plate, well = ome.get("plate"), ome.get("well")
    lists = []
    if isinstance(plate, dict):
        lists += [
            ("NGFF-PL-001", "plate.acquisitions", plate.get("acquisitions"), "id"),
            ("NGFF-PL-019", "plate.columns", plate.get("columns"), "name"),
            ("NGFF-PL-027", "plate.rows", plate.get("rows"), "name"),
        ]
    if isinstance(well, dict):
        lists.append(("NGFF-WL-002", "well.images", well.get("images"), "path"))
    for code, where, members, field in lists:
        values = [member[field] for member in _records(members) if field in member]
        repeated = [value for i, value in enumerate(values) if value in values[:i]]
        if repeated:
            yield code, f"{where}: the {field} {repeated[0]!r} is repeated"


def _labels_findings(ome: dict) -> Iterator[Finding]:
    """Check the document of a ``labels`` group, where the reader added what
    the store holds under ``label_groups``: that it lists paths, and that each
    names a label image with as many datasets as the image
    (``image_datasets``)."""
    groups = ome.get("label_groups")
    if not isinstance(groups, dict):
        return
    count = ome.get("image_datasets")
    intermediate = ome.get("intermediate_groups")
    for path, keys in intermediate.items() if isinstance(intermediate, dict) else ():
        if isinstance(keys, list) and "ome" in keys:
            message = f"labels/{path}: the group between labels and a label image holds OME-Zarr Metadata"
            yield "NZ-LB-001", message
    names = ome.get("labels")
    if not (isinstance(names, list) and all(isinstance(n, str) for n in names)):
        yield "NGFF-LB-001", "labels: the key holds no list of paths"
        return
    for i, name in enumerate(names):
        where = f"labels[{i}]"
        if not isinstance(name, str) or name not in groups:
            continue
        group = groups[name]
        datasets = group.get("datasets") if isinstance(group, dict) else None
        if group is None:
            yield "NGFF-LB-002", f"{where}: the path {name!r} names no label image"
        elif isinstance(count, int) and isinstance(datasets, int) and datasets != count:
            message = (
                f"{where}: the label image has {datasets} datasets, the image {count}"
            )
            yield "NGFF-IL-002", message


def _well_findings(ome: dict) -> Iterator[Finding]:
    """Check that each field of a well names one of the acquisitions of its
    plate, in a document that holds the well beside the plate it belongs to.
    A field must name an acquisition once the plate declares several, and
    the one it names must be declared once the plate declares any."""
    plate, well = ome.get("plate"), ome.get("well")
    if not (isinstance(plate, dict) and isinstance(well, dict)):
        return
    ids = [acquisition.get("id") for acquisition in _records(plate.get("acquisitions"))]
    if not ids:
        return
    for i, image in enumerate(_records(well.get("images"))):
        where = f"well.images[{i}]"
        if "acquisition" not in image:
            if len(ids) < 2:
                continue
            message = f"{where}: the plate declares {len(ids)} acquisitions and the field names none"
            yield "NGFF-WL-008", message
        elif image["acquisition"] not in ids:
            message = f"{where}: the acquisition {image['acquisition']!r} is not one the plate declares"
            yield "NGFF-WL-009", message


def _transformation_findings(ome: dict) -> Iterator[Finding]:
    """Check each coordinate transformation of a document against the axis
    counts of the coordinate systems it maps between."""
    # Transformations sit beside the systems they name: at the root of a
    # standalone transformation, in a scene and in each multiscales entry.
    documents = [("", ome)]
    if isinstance(ome.get("scene"), dict):
        documents.append(("scene.", ome["scene"]))
    documents += [
        (f"multiscales[{m}].", entry)
        for m, entry in enumerate(_records(ome.get("multiscales")))
    ]
    for prefix, document in documents:
        systems = _systems(document)
        transforms = _records(document.get("coordinateTransformations"))
        # The coordinate systems and transformations form a graph; an image
        # a reference names by path counts as one node, its systems being
        # connected through its own multiscales.
        groups = [{("system", name)} for name in systems]
        for i, transform in enumerate(transforms):
            where = f"{prefix}coordinateTransformations[{i}]"
            yield from _dimension_findings(
                where,
                transform,
                _axis_count(transform.get("input"), systems),
                _axis_count(transform.get("output"), systems),
                ome.get("fields"),
                systems,
            )
            ends = []
            for side in ("input", "output"):
                reference = transform.get(side)
                if not isinstance(reference, dict):
                    continue
                if _has_path(reference):
                    ends.append(("path", str(reference["path"])))
                elif _system(reference, systems) is not None:
                    ends.append(("system", reference["name"]))
                elif prefix == "scene.":
                    message = f"{where}.{side}: the scene declares no coordinate system {reference.get('name')!r}"
                    yield "NGFF-SC-006", message
            if ends:
                joined = [g for g in groups if g & set(ends)]
                groups = [g for g in groups if g not in joined]
                groups.append(set(ends).union(*joined))
        if prefix and len(groups) > 1:
            message = f"{prefix.rstrip('.')}: the coordinate systems fall into {len(groups)} groups no transformation links"
            yield "NGFF-CT-042", message
        for d, dataset in enumerate(_records(document.get("datasets"))):
            transforms = _records(dataset.get("coordinateTransformations"))
            for i, transform in enumerate(transforms):
                # A dataset's array has as many dimensions as the system it
                # maps to has axes.
                count = _axis_count(transform.get("output"), systems)
                yield from _dimension_findings(
                    f"{prefix}datasets[{d}].coordinateTransformations[{i}]",
                    transform,
                    count,
                    count,
                )


#: The transformation types with as many output axes as input axes.
_KEEPS_COUNT = (
    "identity",
    "scale",
    "translation",
    "rotation",
    "mapAxis",
    "bijection",
    "displacements",
)


def _keeps_count(step: dict) -> bool:
    """Whether a step of a sequence has as many output axes as input axes."""
    if step.get("type") == "sequence":
        return all(
            _keeps_count(inner) for inner in _records(step.get("transformations"))
        )
    return step.get("type") in _KEEPS_COUNT


def _matrix(transform: dict) -> list | None:
    """The rotation or affine matrix ``transform`` holds inline. An empty one
    is none: the matrix is in the array its ``path`` names."""
    matrix = transform.get(transform.get("type"))
    return matrix if isinstance(matrix, list) and matrix else None


def _axes_after(step: dict, count: int | None) -> int | None:
    """The axis count after a step of a sequence, when it follows from the step."""
    kind = step.get("type")
    if kind in _KEEPS_COUNT:
        return count
    if kind == "affine" and _matrix(step) is not None:
        return len(step["affine"])
    if kind == "projectAxis" and count is not None:
        dropped = _length(step.get("droppedInputs", []))
        created = _length(step.get("createdOutputs", []))
        if dropped is not None and created is not None:
            return count - dropped + created
    if kind == "sequence":
        for inner in _records(step.get("transformations")):
            count = _axes_after(inner, count)
        return count
    if kind == "byDimension":
        # Every output axis belongs to exactly one item.
        items = _records(step.get("transformations"))
        outputs = [_length(item.get("outputAxes")) for item in items]
        if None not in outputs:
            return sum(outputs)
    return None


def _orthonormal(matrix: list) -> bool:
    try:
        rotation = np.asarray(matrix, dtype=float)
    except (TypeError, ValueError):
        return False
    return bool(
        np.allclose(
            rotation @ rotation.T,
            np.eye(len(rotation)),
            rtol=0,
            atol=ROTATION_TOLERANCE,
        )
        and abs(np.linalg.det(rotation) - 1) <= ROTATION_TOLERANCE
    )


def _dimension_findings(
    where: str,
    transform: dict,
    n_in: int | None,
    n_out: int | None,
    fields: dict | None = None,
    systems: dict[str, dict] | None = None,
) -> Iterator[Finding]:
    """Check a transformation's parameters against ``n_in`` input and ``n_out``
    output axes, either of which may be unknown, and a coordinate or
    displacement field against the header of the image its path names, which
    the reader added under ``fields``. A transformation inside a wrapper that
    names a coordinate system of ``systems`` is checked against its axes."""
    if systems:
        own_in = _axis_count(transform.get("input"), systems)
        own_out = _axis_count(transform.get("output"), systems)
        n_in = n_in if own_in is None else own_in
        n_out = n_out if own_out is None else own_out
    kind = transform.get("type")
    known = n_in is not None and n_out is not None
    if kind == "identity" and known and n_in != n_out:
        yield "NGFF-CT-015", f"{where}: an identity maps {n_in} axes to {n_out}"
    elif kind in ("scale", "translation") and isinstance(transform.get(kind), list):
        for count in sorted({n_in, n_out} - {None}):
            if len(transform[kind]) != count:
                given = len(transform[kind])
                message = f"{where}: {kind} gives {given} values for {count} axes"
                yield "NGFF-CT-015", message
    elif kind == "rotation":
        if known and n_in != n_out:
            yield "NGFF-CT-026", f"{where}: a rotation maps {n_in} axes to {n_out}"
        matrix = _matrix(transform)
        count = n_in if n_in is not None else n_out
        if matrix is not None:
            if count is None:
                count = len(matrix)
            if len(matrix) != count or any(
                not isinstance(row, list) or len(row) != count for row in matrix
            ):
                message = f"{where}: a rotation of {count} axes needs a {count} x {count} matrix"
                yield "NGFF-CT-030", message
            elif not _orthonormal(matrix):
                message = f"{where}: the rotation matrix is not orthonormal with determinant one"
                yield "NGFF-CT-027", message
    elif kind == "affine" and (matrix := _matrix(transform)) is not None:
        needs = []
        if n_out is not None and len(matrix) != n_out:
            needs.append(f"{n_out} rows for {n_out} output axes")
        if n_in is not None and any(
            not isinstance(row, list) or len(row) != n_in + 1 for row in matrix
        ):
            needs.append(f"rows of {n_in + 1} values for {n_in} input axes")
        elif n_in is None and len({_length(row) for row in matrix}) > 1:
            # Every row holds one value per input axis and the offset.
            needs.append("rows of one length")
        if needs:
            yield (
                "NGFF-CT-025",
                f"{where}: the affine matrix needs " + " and ".join(needs),
            )
    elif kind == "sequence":
        steps = _records(transform.get("transformations"))
        count = n_in
        if count is None and all(_keeps_count(step) for step in steps):
            # Steps that keep their axis count give the input the output's.
            count = n_out
        for index, step in enumerate(steps):
            after = _axes_after(step, count)
            if after is None and index == len(steps) - 1:
                # The last step ends where the sequence does.
                after = n_out
            yield from _dimension_findings(
                f"{where}.transformations[{index}]",
                step,
                count,
                after,
                fields,
                systems,
            )
            count = after
        if count is not None and n_out is not None and count != n_out:
            yield (
                "NGFF-CT-015",
                f"{where}: the sequence ends with {count} axes, its output has {n_out}",
            )
    elif kind == "mapAxis" and isinstance(values := transform.get("mapAxis"), list):
        for count in sorted({n_in, n_out} - {None}):
            if len(values) != count:
                message = (
                    f"{where}: mapAxis gives {len(values)} indices for {count} axes"
                )
                yield "NGFF-CT-017", message
        count = n_in if n_in is not None else len(values)
        if any(value >= count for value in values):
            message = f"{where}: mapAxis {values} indexes beyond the {count} input axes"
            yield "NGFF-CT-018", message
    elif kind == "projectAxis":
        for field, count in (("droppedInputs", n_in), ("createdOutputs", n_out)):
            indices = transform.get(field)
            if count is not None and isinstance(indices, list):
                if any(index >= count for index in indices):
                    message = (
                        f"{where}: {field} {indices} indexes beyond the {count} axes"
                    )
                    yield "NGFF-CT-015", message
        after = _axes_after(transform, n_in)
        if after is not None and n_out is not None and after != n_out:
            message = f"{where}: projectAxis maps {n_in} axes to {after}, its output has {n_out}"
            yield "NGFF-CT-015", message
    elif kind == "byDimension":
        items = _records(transform.get("transformations"))
        # An index that is not a number is reported as NZ-CT-001 below.
        outputs = [
            axis
            for item in items
            if isinstance(item.get("outputAxes"), list)
            for axis in item["outputAxes"]
            if _number(axis)
        ]
        if len(set(outputs)) < len(outputs) or (
            n_out is not None and sorted(outputs) != list(range(n_out))
        ):
            message = f"{where}: the items produce the output axes {sorted(outputs)}, not each output axis once"
            yield "NGFF-CT-037", message
        if n_in is not None and any(
            not 0 <= axis < n_in
            for item in items
            if isinstance(item.get("inputAxes"), list)
            for axis in item["inputAxes"]
            if _number(axis)
        ):
            message = f"{where}: an item's inputAxes index beyond the {n_in} input axes"
            yield "NGFF-CT-015", message
        for index, item in enumerate(items):
            for field in ("inputAxes", "outputAxes"):
                values = item.get(field)
                if isinstance(values, list) and not all(map(_axis_index, values)):
                    message = f"{where}.transformations[{index}]: {field} {values} holds an index that is not a zero-based integer"
                    yield "NZ-CT-001", message
        # Each item's transformation maps as many axes as the item lists.
        for index, item in enumerate(items):
            if isinstance(item.get("transformation"), dict):
                yield from _dimension_findings(
                    f"{where}.transformations[{index}].transformation",
                    item["transformation"],
                    _length(item.get("inputAxes")),
                    _length(item.get("outputAxes")),
                    fields,
                    systems,
                )
    elif isinstance(kind, str) and kind in _FIELD_AXIS and isinstance(fields, dict):
        path = transform.get("path")
        if isinstance(path, str) and path in fields:
            yield from _field_findings(where, transform, fields[path], n_in, n_out)
    elif kind == "bijection":
        if known and n_in != n_out:
            yield "NGFF-CT-040", f"{where}: a bijection maps {n_in} axes to {n_out}"
        for direction, counts in (
            ("forward", (n_in, n_out)),
            ("inverse", (n_out, n_in)),
        ):
            if isinstance(transform.get(direction), dict):
                yield from _dimension_findings(
                    f"{where}.{direction}",
                    transform[direction],
                    *counts,
                    fields,
                    systems,
                )


#: The axis type that holds the vector components of each field transformation.
_FIELD_AXIS = {"coordinates": "coordinate", "displacements": "displacement"}


def _field_findings(
    where: str, transform: dict, field: dict | None, n_in: int | None, n_out: int | None
) -> Iterator[Finding]:
    """Check a coordinate or displacement field against the image its path
    names: ``field`` holds the axes of that image's intrinsic coordinate
    system and the shape of its first array, or is None where the path names
    no multiscale image."""
    kind, path = transform["type"], transform["path"]
    if not isinstance(field, dict):
        yield "NGFF-CT-031", f"{where}: the path {path!r} names no multiscale image"
        return
    axes = _records(field.get("axes"))
    component = [
        i for i, axis in enumerate(axes) if axis.get("type") == _FIELD_AXIS[kind]
    ]
    if len(component) != 1 or axes[component[0]].get("discrete") is not True:
        message = f"{where}: the field at {path!r} has no single axis of type {_FIELD_AXIS[kind]!r} with discrete true"
        yield "NGFF-CT-032", message
        return
    # The vector axis sits after a time axis and before the space axes.
    types = [axis.get("type") for axis in axes]
    if "space" in types[: component[0]] or "time" in types[component[0] + 1 :]:
        message = f"{where}: the {_FIELD_AXIS[kind]} axis of the field at {path!r} is not after the time axis and before the space axes"
        yield "NZ-CT-002", message
    shape = field.get("shape")
    if not isinstance(shape, list):
        return
    if n_in is not None and len(shape) != n_in + 1:
        message = f"{where}: the field at {path!r} has {len(shape)} dimensions for {n_in} input axes"
        yield "NGFF-CT-033", message
    length = shape[component[0]] if component[0] < len(shape) else None
    if kind == "coordinates" and n_out is not None and length != n_out:
        message = f"{where}: the field at {path!r} holds {length} coordinates for {n_out} output axes"
        yield "NGFF-CT-034", message
    if kind == "displacements":
        # With N + 1 dimensions and N displacements, the field alone tells N.
        counts = {n_in, n_out} - {None} or {len(shape) - 1}
        for count in sorted(counts):
            if length != count:
                message = f"{where}: the field at {path!r} holds {length} displacements for {count} axes"
                yield "NGFF-CT-035", message
