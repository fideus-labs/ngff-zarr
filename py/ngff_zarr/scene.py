# SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC
# SPDX-License-Identifier: MIT
"""Scenes: images that share a spatial relationship (OME-Zarr 0.6).

A scene is the Zarr group above a set of multiscale images. Its ``ome.scene``
metadata declares the coordinate transformations between the images'
coordinate systems and, optionally, coordinate systems of its own, such as a
common world system the images map into. Transformation parameters stored as
arrays, displacement fields and the rotation and affine matrices the writer
moves out of the JSON document, live in a ``coordinateTransformations``
subgroup beside the images. The layout is specified at
https://ngff.openmicroscopy.org/0.6/#scene-md.
"""

from __future__ import annotations

import copy
import os
import posixpath
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from typing import Any

from ._matrix_transform_arrays import (
    check_matrix_destinations,
    externalize_matrix_transforms,
    is_path_below_root,
    iter_transforms,
    resolve_matrix_transforms,
    stored_matrix_paths,
    write_matrix_arrays,
)
from ._store_types import StoreLike
from ._supported_versions import V06_ONDISK_VERSION, NgffVersion
from .multiscales import NgffMultiscales
from .v06.zarr_metadata import (
    Axis,
    CoordinateSystem,
    CoordinateSystemIdentifier,
    Transform,
)
from .v06.zarr_metadata import Metadata as Metadata_v06

#: The versions whose metadata model defines scenes.
SCENE_VERSIONS = (NgffVersion.V06, NgffVersion.V09dev1)


@dataclass
class NgffScene:
    """Images that share a spatial relationship, and the transformations between them.

    ``images`` maps each image's path below the scene group to its
    multiscales. ``coordinateTransformations`` relate the images' coordinate
    systems to each other and to ``coordinateSystems``, the systems the scene
    declares itself. Each end of a transformation is a
    :class:`~ngff_zarr.CoordinateSystemIdentifier`: with a ``path`` it names a
    coordinate system of that image, without one a system of the scene. The
    first scene coordinate system is the reference a viewer displays by
    default.
    """

    images: dict[str, NgffMultiscales]
    coordinateTransformations: list[Transform]
    coordinateSystems: list[CoordinateSystem] | None = None

    def to_ome_zarr(self, store: StoreLike, **kwargs: Any) -> None:
        """Write this scene and its images to an OME-Zarr store.

        Convenience method that delegates to :func:`ngff_zarr.to_ome_zarr`.
        See that function for full parameter documentation.
        """
        from .to_ngff_zarr import to_ome_zarr

        to_ome_zarr(store, self, **kwargs)

    @classmethod
    def from_ome_zarr(cls, store: StoreLike, **kwargs: Any) -> NgffScene:
        """Read an OME-Zarr scene store into an NgffScene.

        Convenience classmethod that delegates to :func:`ngff_zarr.from_ome_zarr`
        with ``kind="scene"``, which refuses a store that holds no scene.
        """
        from .from_ngff_zarr import from_ome_zarr

        return from_ome_zarr(store, **{**kwargs, "kind": "scene"})


def _check_image_path(path: object, parent: str = "scene group") -> None:
    """Reject an image path that is not a plain path below its *parent* group.

    The path is joined to the store; see :func:`is_path_below_root` for the
    characters a store does not read as written.
    """
    if not is_path_below_root(path):
        raise ValueError(
            f"Image path {path!r} must be a relative path below the {parent}."
        )


def _image_systems(multiscales: NgffMultiscales) -> list[CoordinateSystem]:
    """The coordinate systems the image carries once written at 0.6."""
    return list(multiscales.metadata.to_version("0.6").coordinateSystems)


def _field_paths(transforms: list[Transform], matrices: bool = True) -> set[str]:
    """The paths of the arrays and field groups the transformations reference.

    Without ``matrices``, the paths of the rotation and affine matrices are
    left out: the writer stores those arrays itself.
    """
    paths: set[str] = set()
    for transform in transforms:
        path = getattr(transform, "path", None)
        if isinstance(path, str) and (
            matrices or transform.type not in ("rotation", "affine")
        ):
            paths.add(path)
        paths |= _field_paths(
            [
                item.transformation if hasattr(item, "transformation") else item
                for item in getattr(transform, "transformations", None) or ()
            ],
            matrices,
        )
        paths |= _field_paths(
            [
                nested
                for nested in (
                    getattr(transform, "forward", None),
                    getattr(transform, "inverse", None),
                )
                if nested is not None
            ],
            matrices,
        )
    return paths


def _externalize_matrices(
    transforms: list[Transform], serialized: list[dict], reserved: Iterable[str] = ()
) -> tuple[dict, list[str]]:
    """Move the matrices in ``serialized``, the written ``transforms``, into arrays.

    Returns the matrices to write, keyed by path below the group as
    :func:`~ngff_zarr._matrix_transform_arrays.externalize_matrix_transforms`
    assigns them, and the sorted paths of the stored nodes the transformations
    reference and the writer does not produce: the fields, and a matrix array
    a transform names without holding its values. ``reserved`` holds the paths
    the write uses for other nodes, the images; no matrix may land on one of
    those or on a field.
    """
    arrays = externalize_matrix_transforms(
        serialized, [*reserved, *_field_paths(transforms, matrices=False)]
    )
    return arrays, sorted(_field_paths(transforms) - set(arrays))


def _check_scene(
    scene: NgffScene, version: str = "0.6", fields: dict | None = None
) -> None:
    """Raise ``ValueError`` unless the scene is one OME-Zarr ``version`` can express.

    Every image path stays below the scene group; the scene's coordinate
    systems carry unique names and an axis model the version allows; every
    transformation names its ends, they resolve, to a system the scene
    declares or to one of the image at its path, and the transformation holds
    for the two systems it joins, with the header of each field image
    ``fields`` holds by path. The rules that read the scene document alone,
    such as its connected graph, run on it through ``check_rules``.
    """
    from .to_ngff_zarr import _AxisView, _gate_axis_views
    from .v06.zarr_metadata import validate_transform
    from .validate import Problem, ValidationError

    for path in scene.images:
        _check_image_path(path)
    if not scene.coordinateTransformations:
        raise ValueError("A scene declares at least one coordinate transformation.")

    # A repeated name breaks NGFF-CS-003, which the rules report.
    local = {system.name: system for system in scene.coordinateSystems or []}
    if "" in local or None in local:
        raise ValueError(
            "Scene coordinateSystems names must be non-empty; "
            f"got {[s.name for s in scene.coordinateSystems]}."
        )
    _gate_axis_views(
        [
            (f"scene.coordinateSystems[{index}].axes", _AxisView(list(system.axes)))
            for index, system in enumerate(scene.coordinateSystems or [])
        ],
        version,
    )

    for index, transform in enumerate(scene.coordinateTransformations):
        systems = []
        for side in ("input", "output"):
            where = f"coordinateTransformations[{index}].{side}"
            reference = getattr(transform, side, None)
            if reference is None or reference.name is None:
                raise ValueError(
                    f"{where} must name a coordinate system: a "
                    "CoordinateSystemIdentifier with a name, and the path of the "
                    "image that declares it unless the scene does."
                )
            if reference.path is None:
                # A name the scene does not declare breaks NGFF-SC-006, which
                # the rules report on the scene document.
                if reference.name in local:
                    systems.append(local[reference.name])
                continue
            image = scene.images.get(reference.path)
            if image is None:
                message = (
                    f"scene.{where}: references image {reference.path!r}, which "
                    f"the scene does not contain; its images are {sorted(scene.images)}"
                )
                raise ValidationError([Problem("NGFF-SC-007", message)])
            declared = {system.name: system for system in _image_systems(image)}
            if reference.name not in declared:
                message = (
                    f"scene.{where}: names coordinate system {reference.name!r} of "
                    f"image {reference.path!r}, which declares {sorted(declared)}"
                )
                raise ValidationError([Problem("NGFF-SC-007", message)])
            systems.append(declared[reference.name])

        if len(systems) < 2:
            continue
        # The rules, against the two systems the transformation joins, which
        # may belong to images. They resolve a reference by name, so the probe
        # names its ends apart when both refer to systems that share a name.
        where = f"coordinateTransformations[{index}]"
        names = [transform.input.name, transform.output.name]
        if names[0] == names[1]:
            names = ["input", "output"]
        probe = copy.copy(transform)
        probe.input = CoordinateSystemIdentifier(name=names[0])
        probe.output = CoordinateSystemIdentifier(name=names[1])
        try:
            validate_transform(
                probe,
                [
                    CoordinateSystem(name=names[0], axes=systems[0].axes),
                    CoordinateSystem(name=names[1], axes=systems[1].axes),
                ],
                version,
                fields,
            )
        except ValidationError as invalid:
            raise ValidationError(
                [
                    # The probe is the only transformation of its document.
                    Problem(
                        problem.code,
                        problem.message.replace(
                            "coordinateTransformations[0]", f"scene.{where}", 1
                        ),
                    )
                    for problem in invalid.problems
                ]
            ) from invalid

    # The rules see the images the scene document references; one that no
    # transformation references would stand apart from the graph.
    referenced = {
        reference.path
        for transform in scene.coordinateTransformations
        for reference in (transform.input, transform.output)
        if reference is not None and reference.path is not None
    }
    if unlinked := sorted(set(scene.images) - referenced):
        message = f"scene: no transformation links the images {unlinked}"
        raise ValidationError([Problem("NGFF-CT-042", message)])


def _stored_field_headers(store_path, document: dict[str, Any]) -> dict:
    """The header of each field image the scene's transformations name that
    the store at ``store_path`` already holds, by path."""
    from .from_ngff_zarr import _open_root_node
    from .validate import _field_header

    headers = {}
    for transform in iter_transforms(document.get("coordinateTransformations")):
        path = transform.get("path")
        if transform.get("type") not in ("coordinates", "displacements"):
            continue
        if not is_path_below_root(path):
            continue
        location = store_path.joinpath(*path.split("/"))
        if (location / "zarr.json").exists():
            headers[path] = _field_header(_open_root_node(str(location), None))
    return headers


def _scene_to_dict(scene: NgffScene) -> dict[str, Any]:
    """Serialize the scene's metadata to its ``ome.scene`` object."""
    from .to_ngff_zarr import _remove_none_values

    document: dict[str, Any] = {}
    if scene.coordinateSystems is not None:
        document["coordinateSystems"] = [
            _remove_none_values(asdict(system)) for system in scene.coordinateSystems
        ]
    document["coordinateTransformations"] = [
        _remove_none_values(transform.to_dict())
        for transform in scene.coordinateTransformations
    ]
    return document


def _resolve_matrices(document: dict[str, Any], store: Any) -> dict[str, Any]:
    """``document`` with each rotation and affine matrix it stores in an array
    below ``store``, the group it was read from, loaded inline."""
    return {
        **document,
        "coordinateTransformations": resolve_matrix_transforms(
            document.get("coordinateTransformations") or [], store
        ),
    }


def _scene_from_dict(
    document: dict[str, Any], version: str | None
) -> tuple[list[CoordinateSystem] | None, list[Transform]]:
    """Parse an ``ome.scene`` object into its coordinate systems and transformations."""
    from .v09.zarr_metadata import _filter_axis_dict

    systems = None
    if document.get("coordinateSystems") is not None:
        systems = [
            CoordinateSystem(
                name=entry["name"],
                axes=[Axis(**_filter_axis_dict(axis)) for axis in entry["axes"]],
            )
            for entry in document["coordinateSystems"]
        ]
    raw = document.get("coordinateTransformations") or []
    transforms = Metadata_v06._parse_transforms(raw, systems or [], version)
    # The multiscales parser keeps a reference only when its name resolves in
    # the systems it is given. A scene's references mostly name systems of its
    # images, so they are restored as written.
    for transform, entry in zip(transforms, raw):
        for side in ("input", "output"):
            reference = entry.get(side)
            if isinstance(reference, dict):
                setattr(
                    transform,
                    side,
                    CoordinateSystemIdentifier(
                        path=reference.get("path"), name=reference.get("name")
                    ),
                )
    return systems, transforms


def _child_store(store: StoreLike, path: str) -> str:
    """The store of the image at ``path`` below the scene group."""
    if not isinstance(store, (str, os.PathLike)):
        raise TypeError(
            "A scene is read from a local directory path, a remote URL or an "
            f".ozx path; got {type(store).__name__}."
        )
    return f"{os.fspath(store).rstrip('/')}/{path}"


def _write_scene(
    store: StoreLike,
    scene: NgffScene,
    version: str,
    overwrite: bool,
    consolidate_metadata: bool,
    **kwargs: Any,
) -> None:
    """Write a scene and its images to a directory store; see ``to_ome_zarr``.

    The scene metadata lands in the root group's ``ome.scene`` and each image
    is written below its path with :func:`~ngff_zarr.to_ome_zarr`, at
    ``version``, with ``kwargs``. The scene is checked against the spec
    first (see :func:`_check_scene`); nothing is written when it fails. Each
    rotation and affine matrix goes to a float64 array below the scene group,
    at ``coordinateTransformations/<name>`` unless the transform names a
    ``path`` (see :mod:`~ngff_zarr._matrix_transform_arrays`). A
    transformation that references an array or a field group by ``path``,
    such as a ``displacements`` field, needs that node written first, below
    the scene's store, and the scene written with ``overwrite=False``, which
    also keeps the root group's other attributes.
    """
    from ._zarrista_utils import consolidate_metadata as _consolidate_metadata
    from ._zarrista_utils import (
        create_zarrista_group,
        create_zarrista_subgroup,
        normalize_store,
        read_group_attributes,
    )
    from .to_ngff_zarr import to_ome_zarr

    if version not in SCENE_VERSIONS:
        raise ValueError(
            f"Scene metadata is defined from OME-Zarr 0.6; got version {version!r}."
        )
    document = _scene_to_dict(scene)
    from .to_ngff_zarr import (
        _gate_top_level_transforms,
        _multiscales_entry,
        _prepare_metadata,
    )
    from .validate import check_rules

    store_path = normalize_store(store)
    # Nothing is written until the scene, the fields it names and each image
    # pass the checks a validated read runs.
    headers = _stored_field_headers(store_path, document)
    check_rules({"ome": {"scene": document, "fields": headers}}, version)
    _check_scene(scene, version, headers)
    for multiscales in scene.images.values():
        metadata, _, _ = _prepare_metadata(multiscales, version)
        _gate_top_level_transforms(multiscales.metadata, metadata, version)
        _multiscales_entry(metadata, version)
    # The matrices go to arrays below the scene group, as an image's do; the
    # images and the fields claim their paths first.
    matrix_arrays, fields = _externalize_matrices(
        scene.coordinateTransformations,
        document["coordinateTransformations"],
        scene.images,
    )
    # A field transformation points at a node of the store, which the scene
    # writer does not produce: it has to be there already, so it is written
    # first and the scene keeps it.
    for path in [*fields, *matrix_arrays]:
        _check_image_path(path)
    if fields and overwrite:
        raise ValueError(
            f"The scene's transformations reference the nodes {fields}; write "
            "those first with to_ome_zarr() below the scene's store, then the "
            "scene with overwrite=False so they are kept."
        )
    for path in fields:
        if not (store_path.joinpath(*path.split("/")) / "zarr.json").exists():
            raise ValueError(
                f"The scene's transformations reference {path!r}, which the "
                "store does not hold; write it first with to_ome_zarr() below "
                "the scene's store, then the scene with overwrite=False."
            )
    if fields:
        # A matrix named by path is read from the store, as a validated read
        # reads it.
        stored = _resolve_matrices(_scene_to_dict(scene), store_path)
        check_rules({"ome": {"scene": stored, "fields": headers}}, version)
        systems, transforms = _scene_from_dict(stored, version)
        resolved = NgffScene(
            images=scene.images,
            coordinateTransformations=transforms,
            coordinateSystems=systems,
        )
        _check_scene(resolved, version, headers)
    if not overwrite:
        # The store keeps what it holds: a matrix may only replace an array
        # the current root already names as one.
        check_matrix_destinations(
            store_path,
            matrix_arrays,
            stored_matrix_paths(read_group_attributes(store_path, zarr_format=3)),
        )
    ondisk = V06_ONDISK_VERSION.value if version == "0.6" else version
    root_attrs = {"ome": {"version": ondisk, "scene": document}}
    # The arrays land before the root names them, so a failed write leaves a
    # kept store readable; an overwrite clears the store when it creates the
    # root, so there they follow it.
    if not overwrite:
        write_matrix_arrays(store_path, matrix_arrays)
    create_zarrista_group(store_path, root_attrs, 3, overwrite=overwrite)
    if overwrite:
        write_matrix_arrays(store_path, matrix_arrays)
    for path in fields:
        parent = posixpath.dirname(path)
        if parent:
            create_zarrista_subgroup(store_path, parent, None, 3)
    for path, multiscales in scene.images.items():
        parent = posixpath.dirname(path)
        if parent:
            create_zarrista_subgroup(store_path, parent, None, 3)
        to_ome_zarr(
            store_path.joinpath(*path.split("/")),
            multiscales,
            version=version,
            overwrite=True,
            consolidate_metadata=False,
            **kwargs,
        )
    if consolidate_metadata:
        _consolidate_metadata(store_path, 3)


def _read_scene(
    store: StoreLike,
    root_attrs: dict[str, Any],
    validate: bool,
    version: str | None,
    storage_options: dict | None,
    array_store: Any,
    node: Any,
) -> NgffScene:
    """Read the scene ``root_attrs`` declares, with the images it references.

    ``store`` is what the caller passed to ``from_ome_zarr``: a local directory
    path, a remote URL or an ``.ozx`` path, below which each referenced image is
    read with :func:`~ngff_zarr.from_ome_zarr`. ``array_store`` is the opened
    form of it that ``root_attrs`` was read from, from which the matrices
    stored in arrays are read. ``node`` is the scene group opened from it,
    below which the field rules read the field images the scene names.
    ``validate`` checks the root against the bundled ``scene`` schema,
    validates each image, and runs the spec checks of :func:`_check_scene` on
    the result.
    """
    from .from_ngff_zarr import _NoValidZarrGroupError, from_ome_zarr
    from .parse_metadata import _detect_version
    from .validate import Problem, ValidationError

    document = root_attrs["ome"]["scene"]
    if not isinstance(document, dict):
        raise ValueError(f"The 'ome.scene' entry must be an object; got {document!r}.")
    if version is None:
        version = _detect_version(root_attrs).value
    if validate:
        from .validate import rule_problems, schema_problems

        # The schema reads the document as stored, before any matrix is loaded.
        if problems := schema_problems(root_attrs, version, model="scene"):
            raise ValidationError(problems)
    document = _resolve_matrices(document, array_store)
    if validate:
        from .validate import field_headers

        # The field rules read the header of each field image the scene names.
        fields = field_headers(document.get("coordinateTransformations"), node)
        resolved = {"ome": {**root_attrs["ome"], "scene": document, "fields": fields}}
        if problems := rule_problems(resolved, version):
            raise ValidationError(problems)

    systems, transforms = _scene_from_dict(document, version)
    images: dict[str, NgffMultiscales] = {}
    for transform in transforms:
        for reference in (transform.input, transform.output):
            path = getattr(reference, "path", None)
            if path is not None and path not in images:
                # The path comes from the store's own metadata and is joined
                # to the store, so it must not reach outside the scene group.
                _check_image_path(path)
                try:
                    image = from_ome_zarr(
                        _child_store(store, path),
                        validate=validate,
                        storage_options=storage_options,
                    )
                except _NoValidZarrGroupError:
                    if not validate:
                        raise
                    message = f"scene: the path {path!r} names no image group"
                    raise ValidationError([Problem("NGFF-SC-007", message)]) from None
                if not isinstance(image, NgffMultiscales):
                    raise ValueError(
                        f"The scene references image {path!r}, but that node "
                        "holds a scene rather than a multiscales image."
                    )
                images[path] = image
    scene = NgffScene(
        images=images,
        coordinateTransformations=transforms,
        coordinateSystems=systems,
    )
    if validate:
        _check_scene(scene, version, fields)
    return scene
