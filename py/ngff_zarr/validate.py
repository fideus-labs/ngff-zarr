# SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC
# SPDX-License-Identifier: MIT
import json
import posixpath
import warnings
from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING

from importlib_resources import files as file_resources
from packaging import version as packaging_version

from ._matrix_transform_arrays import is_path_below_root
from ._supported_versions import (
    V06_ONDISK_VERSION,
    V06_SUPERSEDED_TAGS,
    NgffVersion,
    is_v06_version,
)

if TYPE_CHECKING:
    from importlib_resources.abc import Traversable
    from referencing import Registry

NGFF_URI = "https://ngff.openmicroscopy.org"


@cache
def _bundled_versions() -> frozenset:
    """The versions that have a bundled ``spec/<version>/schemas`` tree."""
    spec = file_resources("ngff_zarr").joinpath("spec")
    return frozenset(
        entry.name
        for entry in spec.iterdir()
        if entry.is_dir() and entry.joinpath("schemas").is_dir()
    )


def _schemas_dir(version: str) -> "Traversable":
    """Locate the bundled ``schemas`` directory that holds ``version``.

    A pre-release shares the tree of the release it leads to: the bundled 0.6
    schemas carry the released ``0.6`` tag, and a pre-release string such as
    ``0.6rc0`` or ``0.6.dev4`` that a 0.6 store records on disk still resolves
    to ``spec/0.6`` through ``packaging``'s ``base_version``.

    The version is matched against the bundled directory names rather than
    joined onto the path as given, because it reaches here straight from a
    store's own metadata.
    """
    available = _bundled_versions()
    name = str(version)
    if name not in available:
        try:
            parsed = packaging_version.parse(name)
        except packaging_version.InvalidVersion:
            name = ""
        else:
            # Only a pre-release leads to a release. A post-release or a local
            # version shares a base version with one without being it.
            name = parsed.base_version if parsed.is_prerelease else ""
        if name not in available:
            raise ValueError(
                f"No JSON Schema is bundled for OME-Zarr version {version!r}. "
                f"Bundled versions: {', '.join(sorted(available))}."
            )
    return file_resources("ngff_zarr").joinpath("spec").joinpath(name, "schemas")


def load_schema(
    version: str = "0.4", model: str = "image", strict: bool = False
) -> dict:
    strict_str = ""
    if strict:
        strict_str = "strict_"
    schema = _schemas_dir(version).joinpath(f"{strict_str}{model}.schema").read_text()
    return json.loads(schema)


@cache
def _schema_registry(version: str) -> "Registry":
    """Register every bundled schema for ``version`` under its own ``$id``.

    From 0.6 the spec splits axes, coordinate systems and coordinate
    transformations into their own files, which ``image.schema`` reaches by
    absolute ``$id`` URL. Validation is offline, so nothing dereferences those
    URLs: each sibling file has to be in the registry for the references to
    resolve. The pre-0.6 schemas keep the same layout, where the only
    cross-file references are ``strict_*`` wrappers around their base schema.
    """
    from referencing import Registry, Resource
    from referencing.jsonschema import DRAFT202012

    resources = []
    for entry in _schemas_dir(version).iterdir():
        if not entry.name.endswith(".schema"):
            continue
        contents = json.loads(entry.read_text())
        # Some bundled schemas omit ``$schema``; they all predate 2020-12 draft
        # divergences, so the draft the validator runs is the right default.
        resource = Resource.from_contents(contents, default_specification=DRAFT202012)
        resources.append((contents.get("$id", NGFF_URI), resource))
    return Registry().with_resources(resources)


def validate(
    attributes: dict,
    version: str | None = None,
    model: str | None = None,
    strict: bool = False,
) -> None:
    """Check a group's attributes against the OME-Zarr specification: the
    official JSON Schema of each kind of OME-Zarr Metadata they hold, then the
    rules beyond it.

    Parameters
    ----------
    attributes:
        The parsed group attributes to check.
    version:
        The OME-Zarr version to check against; the one ``attributes`` declare
        when omitted. A pre-release resolves to the release it leads to.
    model:
        A schema the group is read as (``image``, ``label``, ``plate``,
        ``well``, ``scene``), checked even when ``attributes`` lack its key.
    strict:
        Use the ``strict_*`` variant of each schema that has one.

    Raises
    ------
    ImportError
        When the optional ``[validate]`` extra is not installed.
    ValueError
        When no schema tree is bundled for ``version``.
    ValidationError
        Listing every problem, when the attributes break the specification.
    """
    try:
        import jsonschema  # noqa: F401
    except ImportError:
        raise ImportError(
            "jsonschema is required to validate NGFF metadata - install the ngff-zarr[validate] extra"
        )
    if version is None:
        version = document_version(attributes)
    if problems := group_problems(attributes, version, model=model, strict=strict):
        raise ValidationError(problems)


@dataclass(frozen=True)
class Problem:
    """One way a group of an OME-Zarr store breaks the specification."""

    #: The rule broken, or ``schema`` for the official JSON Schema.
    code: str
    message: str
    #: The group, as a path below the store root.
    path: str = ""

    def __str__(self) -> str:
        where = f" at '{self.path}'" if self.path else ""
        return f"[{self.code}]{where} {self.message}"


class ValidationError(ValueError):
    """The metadata of an OME-Zarr store breaks the specification.

    ``problems`` lists every way it does.
    """

    def __init__(self, problems: list[Problem]) -> None:
        self.problems = problems
        super().__init__("\n".join(str(problem) for problem in problems))


#: The JSON Schema each kind of OME-Zarr Metadata is checked against.
_SCHEMA_OF_KEY = {
    "multiscales": "image",
    "image-label": "label",
    "plate": "plate",
    "well": "well",
    "scene": "scene",
    "bioformats2raw.layout": "bf2raw",
    "series": "ome",
}


@cache
def _validator(version: str, model: str):
    from jsonschema import Draft202012Validator

    return Draft202012Validator(
        load_schema(version, model), registry=_schema_registry(version)
    )


def schema_problems(
    attributes: dict,
    version: str,
    path: str = "",
    model: str | None = None,
    strict: bool = False,
) -> list[Problem]:
    """Check a group's attributes against the JSON Schema of each kind of
    OME-Zarr Metadata they hold, at ``version``.

    ``model`` names the schema the group is read as (``image``, ``plate``,
    ``well``, ``scene``): it is checked even when the attributes lack its key.
    ``strict`` uses the ``strict_*`` variant of each schema that has one."""
    ome = attributes.get("ome", attributes)
    if not isinstance(ome, dict):
        return [Problem("schema", "'ome' is not a JSON object", path)]
    if "ome" in attributes and "version" not in ome:
        return [Problem("NGFF-GN-001", "the 'ome' metadata has no 'version'", path)]
    tag = ome.get("version")
    if isinstance(tag, str) and tag in V06_SUPERSEDED_TAGS:
        # Earlier releases wrote this 0.6 pre-release tag, which the bundled
        # schemas no longer list; the rest of the document is checked as 0.6.
        warnings.warn(
            f"OME-Zarr store carries the superseded 0.6 pre-release tag "
            f"{tag!r}; validating it as {V06_ONDISK_VERSION.value!r}. "
            "upgrade_ome_zarr(store, version='0.6') rewrites the tag.",
            stacklevel=3,
        )
        ome = {**ome, "version": V06_ONDISK_VERSION.value}
        attributes = {**attributes, "ome": ome}
        version = V06_ONDISK_VERSION.value
    tree = _schemas_dir(version)
    if model and not tree.joinpath(f"{model}.schema").is_file():
        return [
            Problem("schema", f"OME-Zarr {version} defines no {model} metadata", path)
        ]
    names = [
        name
        for key, name in _SCHEMA_OF_KEY.items()
        if (key in ome or name == model) and tree.joinpath(f"{name}.schema").is_file()
    ]
    if strict:
        names = [
            f"strict_{name}"
            if tree.joinpath(f"strict_{name}.schema").is_file()
            else name
            for name in names
        ]
    problems = [
        Problem("schema", f"{name}.schema, {error.json_path}: {error.message}", path)
        for name in names
        for error in _validator(version, name).iter_errors(attributes)
    ]
    # A group read as a kind holds its metadata, which the 0.4 label, plate
    # and well schemas do not require.
    key = next((k for k, name in _SCHEMA_OF_KEY.items() if name == model), None)
    if (
        key is not None
        and key not in ome
        and not any(p.message.startswith(f"{model}.schema") for p in problems)
    ):
        message = f"{model}.schema, $: {key!r} is a required property"
        problems.append(Problem("schema", message, path))
    return problems


def rule_problems(document: dict, version: str, path: str = "") -> list[Problem]:
    """Check a group's attributes against the rules beyond the JSON Schema
    (``ngff_zarr.rules``). ``document`` holds the matrices the group keeps in
    arrays inline: the rules read values, the schema reads what is stored."""
    from . import rules

    if is_v06_version(version):
        version = NgffVersion.V06.value
    return [
        Problem(code, message, path)
        for code, message in rules.rule_problems(document, version)
    ]


def check_rules(attributes: dict, version: str) -> None:
    """Raise :class:`ValidationError` for the rules ``attributes`` break at
    ``version``: the writers' check of what they are about to write."""
    if problems := rule_problems(attributes, version):
        raise ValidationError(problems)


def document_version(attributes: dict) -> str:
    """The OME-Zarr version a group's attributes declare.

    From 0.5 it is ``ome.version``; a missing one is reported by
    :func:`schema_problems`. Up to 0.4 each kind of metadata carries its own
    ``version``, and the spec defaults it to 0.4."""
    ome = attributes.get("ome")
    if isinstance(ome, dict):
        tag = ome.get("version")
        return tag if isinstance(tag, str) else NgffVersion.V05.value
    for key in ("multiscales", "image-label", "plate", "well"):
        value = attributes.get(key)
        if key == "multiscales" and isinstance(value, list) and value:
            value = value[0]
        if isinstance(value, dict) and isinstance(value.get("version"), str):
            return value["version"]
    return NgffVersion.V04.value


def group_problems(
    attributes: dict,
    version: str,
    path: str = "",
    model: str | None = None,
    strict: bool = False,
) -> list[Problem]:
    """Check a group's attributes against the JSON Schema and, once the schema
    accepts them, against the rules beyond it."""
    return schema_problems(attributes, version, path, model, strict) or rule_problems(
        attributes, version, path
    )


def well_problems(
    attributes: dict, plate_attributes: dict, version: str, path: str = ""
) -> list[Problem]:
    """Check a well group's attributes against the JSON Schema and, read with
    the acquisitions of the plate it belongs to beside them, against the
    rules: the fields of a well name the acquisitions of its plate. The plate's
    own rules are left to the check of the plate, once."""
    plate = plate_attributes.get("ome", plate_attributes).get("plate")
    acquisitions = plate.get("acquisitions") if isinstance(plate, dict) else None
    ome = attributes.get("ome", attributes)
    return schema_problems(attributes, version, path, "well") or [
        problem
        for problem in rule_problems(
            {"ome": {**ome, "plate": {"acquisitions": acquisitions}}}, version, path
        )
        if not problem.code.startswith("NGFF-PL-")
    ]


def _with_matrices(attributes: dict, store, location: str) -> dict:
    """``attributes``, of the group at ``location`` in ``store``, with the
    matrices its multiscales keep in arrays inline."""
    from ._matrix_transform_arrays import resolve_matrix_transforms

    ome = attributes.get("ome")
    if not isinstance(ome, dict) or not isinstance(ome.get("multiscales"), list):
        return attributes
    multiscales = [
        {
            **entry,
            "coordinateTransformations": resolve_matrix_transforms(
                entry["coordinateTransformations"], store, location or None
            ),
        }
        if isinstance(entry, dict) and entry.get("coordinateTransformations")
        else entry
        for entry in ome["multiscales"]
    ]
    return {**attributes, "ome": {**ome, "multiscales": multiscales}}


def _with_arrays(attributes: dict, node) -> dict:
    """``attributes``, of the image group ``node``, with the header of the
    array each dataset names (``shape`` and ``data_type``) under its
    ``array`` key, None where the path names no array."""
    ome = attributes.get("ome", attributes)
    if not isinstance(ome, dict) or not isinstance(ome.get("multiscales"), list):
        return attributes

    def with_header(dataset: dict) -> dict:
        path = dataset.get("path")
        if not isinstance(path, str):
            return {**dataset, "array": None}
        if not is_path_below_root(path):
            # The spec allows such a name, but it is not opened, so the array
            # rules skip the dataset.
            return dataset
        try:
            array = node[path]
        except KeyError:
            return {**dataset, "array": None}
        except ValueError:
            # ponytail: a mapping store opens no sharded array, so its header
            # goes unread and the array rules skip it; read the array's
            # metadata document instead if that matters.
            return dataset
        if not hasattr(array, "shape"):
            return {**dataset, "array": None}
        header = {
            "shape": list(array.shape),
            "data_type": str(array.dtype),
            "dimension_names": getattr(array, "dimension_names", None),
        }
        return {**dataset, "array": header}

    multiscales = [
        {
            **entry,
            "datasets": [
                with_header(dataset) if isinstance(dataset, dict) else dataset
                for dataset in entry["datasets"]
            ],
        }
        if isinstance(entry, dict) and isinstance(entry.get("datasets"), list)
        else entry
        for entry in ome["multiscales"]
    ]
    if "ome" in attributes:
        return {**attributes, "ome": {**ome, "multiscales": multiscales}}
    return {**attributes, "multiscales": multiscales}


def _image_problems(
    node, version: str, path: str, store, location: str
) -> list[Problem]:
    """``group_problems`` for the image group ``node``, whose rules read the
    matrices it keeps in arrays and the headers of its arrays."""
    attributes = node.attrs.asdict()
    if problems := schema_problems(attributes, version, path, "image"):
        return problems
    try:
        attributes = _with_matrices(attributes, store, location)
    except ValidationError as error:
        return [Problem(p.code, p.message, path) for p in error.problems]
    return rule_problems(
        _with_references(_with_arrays(attributes, node), node), version, path
    )


def _with_references(attributes: dict, node) -> dict:
    """``attributes``, of the group ``node``, with what the store holds at the
    paths its multiscales transformations name: under ``label_systems`` the
    coordinate systems of each label image an end names, and under ``fields``
    the header of each coordinate or displacement field (see
    :func:`_field_header`); None where the path names no image."""
    from ._matrix_transform_arrays import iter_transforms

    ome = attributes.get("ome")
    if not isinstance(ome, dict) or not isinstance(ome.get("multiscales"), list):
        return attributes
    label_systems, fields = {}, {}
    for entry in ome["multiscales"]:
        if not isinstance(entry, dict):
            continue
        transforms = entry.get("coordinateTransformations")
        for transform in iter_transforms(transforms):
            for side in ("input", "output"):
                reference = transform.get(side)
                path = reference.get("path") if isinstance(reference, dict) else None
                if isinstance(path, str) and path.startswith("labels/"):
                    label = _group(node, path)
                    label_systems[path] = (
                        None if label is None else _system_names(label)
                    )
        fields.update(field_headers(transforms, node))
    return {
        **attributes,
        "ome": {**ome, "label_systems": label_systems, "fields": fields},
    }


def field_headers(transforms, node) -> dict:
    """The :func:`_field_header` of each field image a coordinate or
    displacement transformation in ``transforms`` names below the group
    ``node``, by path; None where the path names no group."""
    from ._matrix_transform_arrays import iter_transforms

    headers = {}
    for transform in iter_transforms(transforms):
        path = transform.get("path")
        if transform.get("type") in ("coordinates", "displacements") and isinstance(
            path, str
        ):
            field = _group(node, path)
            headers[path] = None if field is None else _field_header(field)
    return headers


def _system_names(node) -> list:
    """The names of the coordinate systems the multiscales of ``node`` declare."""
    attributes = node.attrs.asdict()
    ome = attributes.get("ome", attributes)
    entries = ome.get("multiscales") if isinstance(ome, dict) else None
    return [
        system.get("name")
        for entry in (entries if isinstance(entries, list) else [])
        if isinstance(entry, dict) and isinstance(entry.get("coordinateSystems"), list)
        for system in entry["coordinateSystems"]
        if isinstance(system, dict)
    ]


def _field_header(node) -> dict | None:
    """What the field rules read of the field image group ``node``: the axes of
    the coordinate system its first dataset maps to and the shape of that
    dataset's array, or None when ``node`` holds no multiscale image."""
    attributes = node.attrs.asdict()
    ome = attributes.get("ome", attributes)
    entries = ome.get("multiscales") if isinstance(ome, dict) else None
    if not (isinstance(entries, list) and entries and isinstance(entries[0], dict)):
        return None
    entry = entries[0]
    datasets = entry.get("datasets")
    dataset = datasets[0] if isinstance(datasets, list) and datasets else None
    if not isinstance(dataset, dict):
        return None
    # Only the first dataset's array is read.
    first_only = {"multiscales": [{**entry, "datasets": [dataset]}]}
    dataset = _with_arrays(first_only, node)["multiscales"][0]["datasets"][0]
    transforms = dataset.get("coordinateTransformations")
    first = transforms[0] if isinstance(transforms, list) and transforms else {}
    output = first.get("output") if isinstance(first, dict) else None
    name = output.get("name") if isinstance(output, dict) else None
    axes = entry.get("axes")
    systems = entry.get("coordinateSystems")
    for system in systems if isinstance(systems, list) else []:
        if isinstance(system, dict) and system.get("name") == name:
            axes = system.get("axes")
    if "array" in dataset and dataset["array"] is None:
        # The first dataset names no array: no multiscale image is there.
        return None
    header = dataset.get("array")
    return {
        "axes": axes,
        "shape": header.get("shape") if isinstance(header, dict) else None,
    }


def _group(node, name: str):
    """The group ``name`` below ``node``, or None."""
    # A name from the store's own metadata must stay below the group.
    if not is_path_below_root(name):
        return None
    try:
        child = node[name]
    except KeyError:
        return None
    return None if hasattr(child, "shape") else child


def store_problems(
    root, version: str, store, subpath: str | None = None
) -> list[Problem]:
    """Check the image group ``root``, at ``subpath`` in ``store``, its
    ``labels`` group and the label images it lists.

    The rules read the ``labels`` group's document with what the store holds
    beside it: under ``label_groups``, the number of datasets of each label
    image it lists (``{"datasets": n}``, None where there is no group), and
    under ``image_datasets`` the image's."""
    prefix = f"{subpath}/" if subpath else ""
    problems = _image_problems(root, version, "", store, subpath or "")
    labels = _group(root, "labels")
    if labels is None:
        return problems
    attributes = labels.attrs.asdict()
    ome = attributes.get("ome", attributes)
    if not isinstance(ome, dict):
        return [*problems, Problem("schema", "'ome' is not a JSON object", "labels")]
    names = ome.get("labels")
    groups, intermediate = {}, {}
    for name in names if isinstance(names, list) else []:
        if not isinstance(name, str):
            continue
        parts = name.split("/")
        for depth in range(1, len(parts)):
            between = "/".join(parts[:depth])
            group = None if between in intermediate else _group(labels, between)
            if group is not None:
                intermediate[between] = sorted(group.attrs.asdict())
        label = _group(labels, name)
        groups[name] = (
            None if label is None else {"datasets": _label_datasets(label, name)}
        )
        if label is not None:
            # A label image implements the multiscales specification.
            path = f"labels/{name}"
            problems += _image_problems(label, version, path, store, prefix + path)
    document = {
        **ome,
        "label_groups": groups,
        "intermediate_groups": intermediate,
        "image_datasets": _dataset_count(root),
    }
    return problems + rule_problems(document, version, "labels")


def _label_datasets(label, name: str) -> int | None:
    """The number of datasets of the label image group ``label``, at
    ``labels/<name>``, when its original image is the image the ``labels``
    group belongs to, as the default of ``image-label.source.image`` names it."""
    attributes = label.attrs.asdict()
    ome = attributes.get("ome", attributes)
    image_label = ome.get("image-label") if isinstance(ome, dict) else None
    source = image_label.get("source") if isinstance(image_label, dict) else None
    image = source.get("image") if isinstance(source, dict) else None
    if image is not None and posixpath.normpath(f"labels/{name}/{image}") != ".":
        return None
    return _dataset_count(label)


def _dataset_count(node) -> int | None:
    """The number of datasets of the first multiscales entry of ``node``."""
    attributes = node.attrs.asdict()
    ome = attributes.get("ome", attributes)
    entries = ome.get("multiscales") if isinstance(ome, dict) else None
    if isinstance(entries, list) and entries and isinstance(entries[0], dict):
        datasets = entries[0].get("datasets")
        return len(datasets) if isinstance(datasets, list) else None
    return None
