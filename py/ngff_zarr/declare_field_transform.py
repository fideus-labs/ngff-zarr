# SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC
# SPDX-License-Identifier: MIT
"""Declare an RFC-5 ``displacements`` or ``coordinates`` transform on an image.

The field itself is an ordinary multiscale image whose component axis is
typed ``displacement`` or ``coordinate``. The transformation that applies it
lives on the multiscales of the image it moves: one end is that image's
intrinsic coordinate system, ``path`` names the field's group, and the two
systems have as many axes as the field has spatial axes. Building that entry by
hand means reaching into the version metadata model and checking the system
references oneself; this function is that composition, checked, in one call.

Declared and written at 0.6, the store is applicable by this package's own
reader: :func:`~ngff_zarr.ngff_displacement_field_to_itk_transform` rebuilds an
ITK transform from the entry and the field it names.
"""

from dataclasses import replace
from enum import StrEnum

from .multiscales import NgffMultiscales
from .v06.zarr_metadata import (
    Coordinates,
    CoordinateSystemIdentifier,
    Displacements,
)


class FieldTransformType(StrEnum):
    """Which RFC-5 field transformation a field image declares.

    ``Displacements`` holds offsets from each point, ``Coordinates`` the
    output positions themselves. The members are the values, so
    ``FieldTransformType.Displacements == "displacements"`` and a plain
    string still passes.
    """

    Displacements = "displacements"
    Coordinates = "coordinates"


def declare_field_transform(
    multiscales: NgffMultiscales,
    *,
    path: str,
    input_system: str,
    output_system: str,
    transform_type: FieldTransformType | str = FieldTransformType.Displacements,
    interpolation: str = "linear",
) -> NgffMultiscales:
    """Return ``multiscales`` with the field transform declared on it.

    Functional and additive: the argument is not mutated, and the entry is
    appended to any ``coordinateTransformations`` already declared. The result
    must be written at OME-Zarr 0.6 or later; earlier versions cannot carry
    multiscale-level transformations and :func:`~ngff_zarr.to_ome_zarr`
    refuses them.

    :param multiscales: The image the field moves.
    :type  multiscales: NgffMultiscales

    :param path: The path of the field's multiscale image group, relative to
        the image group.
    :type  path: str

    :param input_system: Name of the declared coordinate system the transform
        maps from.
    :type  input_system: str

    :param output_system: Name of the declared coordinate system the transform
        maps onto. One of ``input_system`` and ``output_system`` is the
        image's intrinsic coordinate system.
    :type  output_system: str

    :param transform_type: Which field transformation the declaration is,
        as a :class:`FieldTransformType` member or its string value:
        ``Displacements`` (the field holds offsets from each point) or
        ``Coordinates`` (it holds the output positions themselves).
    :type  transform_type: FieldTransformType | str, optional

    :param interpolation: How a reader interpolates the field between grid
        points.
    :type  interpolation: str, optional

    :return: A new multiscales carrying the declaration.
    :rtype: NgffMultiscales

    :raises ValueError: If a named system is not declared, if neither is the
        intrinsic coordinate system, or if the two differ in dimension.
    """
    if transform_type not in tuple(FieldTransformType):
        msg = (
            f"transform_type must be one of {sorted(map(str, FieldTransformType))}, "
            f"got '{transform_type}'"
        )
        raise ValueError(msg)
    metadata = multiscales.metadata
    declared = {
        system.name: len(system.axes)
        for system in getattr(metadata, "coordinateSystems", None) or []
    }
    for name in (input_system, output_system):
        if name not in declared:
            msg = (
                f"'{name}' names no declared coordinate system "
                f"(declared: {sorted(declared)})"
            )
            raise ValueError(msg)
    intrinsic = metadata.intrinsic_coordinate_system.name
    if intrinsic not in (input_system, output_system):
        msg = (
            f"one of input_system and output_system must be the intrinsic "
            f"coordinate system '{intrinsic}': a multiscales transformation "
            "starts or ends there"
        )
        raise ValueError(msg)
    if declared[input_system] != declared[output_system]:
        msg = (
            f"'{input_system}' names {declared[input_system]} axes and "
            f"'{output_system}' names {declared[output_system]}; a field "
            "transform maps a point onto one of the same dimension, which "
            "is what the field holds per point"
        )
        raise ValueError(msg)

    entry_class = (
        Displacements
        if transform_type == FieldTransformType.Displacements
        else Coordinates
    )
    entry = entry_class(
        input=CoordinateSystemIdentifier(name=input_system),
        output=CoordinateSystemIdentifier(name=output_system),
        path=path,
        interpolation=interpolation,
    )
    metadata = replace(
        metadata,
        coordinateTransformations=[
            *(metadata.coordinateTransformations or []),
            entry,
        ],
    )
    return replace(multiscales, metadata=metadata)
