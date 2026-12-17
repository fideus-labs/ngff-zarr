# SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC
# SPDX-License-Identifier: MIT
"""Compatibility layer between ngff-zarr and zarrista (Rust/zarrs-backed Zarr).

zarrista is v3-focused and its API surface differs from zarr-python in ways
that matter for OME-Zarr writing. The empirically verified constraints this
module works around (see the Phase 01 capability spike):

- No group-create API for either zarr format: group metadata (``zarr.json``
  for format 3, ``.zgroup``/``.zattrs`` for format 2) is hand-written JSON.
- ``ArrayBuilder`` emits only zarr format 3 metadata: format 2 arrays are
  created via ``Array.from_metadata`` with a ``.zarray``-style dict, which
  writes real v2 stores that zarr-python reads back correctly.
- Consolidated ``.zmetadata`` cannot be written by zarrista for format 2:
  it is hand-written by aggregating the per-node JSON documents.
- Every write requires C-contiguous input, and arrays expose ``shape`` as a
  ``list`` and ``dtype`` as zarrista's own ``DataType``: dask interop goes
  through a thin adapter (:class:`_ZarristaArrayAdapter`).
- Supported stores are ``FilesystemStore``/``MemoryStore``/read-only
  ``ZipStore`` only: :func:`normalize_store` restricts targets to local
  directory paths.

Sharding vocabulary differs from zarr-python: the builder chunk grid is the
*shard* (outer chunk) grid and ``subchunk_shape`` is the read chunk, so
ngff-zarr's ``chunks_per_shard`` multiplies ``chunks`` into the builder grid
shape while ``chunks`` itself becomes the subchunk shape.

zarrista is imported lazily inside each function to keep module import cheap.
"""

import ast
import json
import os
import posixpath
import re
import shutil
import sys
import threading
import time
from collections.abc import Mapping, MutableMapping
from pathlib import Path

import dask.array
import numpy as np

from ._v2_store_reader import AttrsDict
from .rfc9_zip import ZipReadStore, is_ozx_path

# Pyodide ships no zarrista: zarr I/O goes through the @fideus-labs/ngff-zarr
# JS package instead.
_USE_JS = sys.platform == "emscripten"

__all__ = [
    "LocalZarrArray",
    "LocalZarrGroup",
    "OME_ROOT_KEYS",
    "consolidate_metadata",
    "create_zarrista_array",
    "create_zarrista_group",
    "create_zarrista_subgroup",
    "has_consolidated_metadata",
    "is_zarrista_array",
    "normalize_store",
    "open_array",
    "open_lazy_array",
    "open_local_node",
    "open_ozx_store",
    "open_zarrista_array",
    "open_zarrista_lazy",
    "open_zip_lazy",
    "read_group_attributes",
    "resolve_store_path",
    "write_dask_array",
    "zarrista_array_to_dask",
]

_BLOSC_SHUFFLE_TO_INT = {"noshuffle": 0, "shuffle": 1, "bitshuffle": 2}
_BLOSC_SHUFFLE_TO_STR = {v: k for k, v in _BLOSC_SHUFFLE_TO_INT.items()}

#: Root attribute keys the OME-Zarr writer owns, across every version.
OME_ROOT_KEYS = frozenset({"multiscales", "omero", "ome"})


def _native_contiguous(value) -> np.ndarray:
    """Return *value* as a C-contiguous, native-byte-order ndarray.

    zarrista ingests write input through DLPack, which rejects both
    non-contiguous buffers and non-native byte order (e.g. big-endian
    ``>u2`` input); the target array's stored byte order comes from its
    metadata, so byteswapping the in-memory values is safe.
    """
    value = np.ascontiguousarray(value)
    if not value.dtype.isnative:
        value = value.astype(value.dtype.newbyteorder("="))
    # numpy's C_CONTIGUOUS flag ignores the strides of size-1 dimensions, so
    # ascontiguousarray can return a view whose singleton-dim strides still
    # point into a larger parent array. DLPack consumers (zarrs) validate the
    # raw strides and reject such views; copy to canonical strides.
    expected_strides = []
    stride = value.itemsize
    for dim in reversed(value.shape):
        expected_strides.append(stride)
        stride *= dim
    if value.strides != tuple(reversed(expected_strides)):
        value = value.copy()
    return value


def _normalize_selection(
    shape, selection
) -> tuple[tuple[slice, ...], list[int], tuple[slice, ...] | None]:
    """``selection`` as one unit-step slice per axis, the axes an integer index
    drops, and the residual striding to apply to the fetched block.

    An ellipsis and missing trailing axes expand to full slices. An integer
    becomes the length-1 slice zarrista reads it as, and its axis is reported
    so numpy semantics, where the axis is dropped, can be restored. A stepped
    (or negative-step) slice becomes the ascending unit-step span covering the
    selected indices, and the residual (``None`` when every step is 1) restores
    the requested stride and direction on the fetched block: zarrista serves
    unit steps only, and the covering span is what its chunks decode anyway.
    """
    if not isinstance(selection, tuple):
        selection = (selection,)
    ndim = len(shape)
    if Ellipsis in selection:
        explicit = [index for index in selection if index is not Ellipsis]
        fill = (slice(None),) * (ndim - len(explicit))
        at = selection.index(Ellipsis)
        selection = selection[:at] + fill + selection[at + 1 :]
        selection = tuple(index for index in selection if index is not Ellipsis)
    selection = selection + (slice(None),) * (ndim - len(selection))
    normalized = []
    dropped = []
    residual = []
    strided = False
    for axis, index in enumerate(selection):
        if isinstance(index, (int, np.integer)):
            index = int(index)
            # Out of range, the length-1 slice would read nothing (or wrap a
            # large negative index onto a valid one): fail as numpy does.
            if not -shape[axis] <= index < shape[axis]:
                msg = (
                    f"index {index} is out of bounds for axis {axis} "
                    f"with size {shape[axis]}"
                )
                raise IndexError(msg)
            if index < 0:
                index += shape[axis]
            normalized.append(slice(index, index + 1))
            residual.append(slice(None))
            dropped.append(axis)
        elif isinstance(index, slice) and index.step not in (None, 1):
            start, stop, step = index.indices(shape[axis])
            picked = range(start, stop, step)
            if not picked:
                # An empty stepped pick is still a stepped slice: mark it strided so a write
                # through it is refused rather than silently permitted as unit-step.
                normalized.append(slice(0, 0))
                residual.append(slice(None))
                strided = True
                continue
            low, high = (picked[-1], picked[0]) if step < 0 else (picked[0], picked[-1])
            normalized.append(slice(low, high + 1))
            # The span's length is |step| * (count - 1) + 1, so striding it from
            # the appropriate end lands exactly on the selected indices.
            residual.append(slice(None, None, step))
            strided = True
        else:
            normalized.append(index)
            residual.append(slice(None))
    return tuple(normalized), dropped, tuple(residual) if strided else None


class _ZarristaArrayAdapter:
    """Minimal numpy-protocol surface over a zarrista ``Array`` for dask.

    zarrista exposes ``shape`` as a ``list``, ``dtype`` as its own
    ``DataType``, has no ``.chunks`` attribute, and rejects non-C-contiguous
    or non-native-byte-order write input. dask needs a tuple ``shape``, a
    numpy ``dtype``, ndarray ``__getitem__`` results, and a tolerant
    ``__setitem__`` (see :func:`_native_contiguous`).

    ``store_path`` and ``node_path`` record where an array of a local store
    lives, so the writer can tell that an image still reads from the store it
    is about to replace. They are ``None`` for arrays without a local
    directory.
    """

    def __init__(
        self, arr, store_path: Path | None = None, node_path: str | None = None
    ):
        self._arr = arr
        self.shape = tuple(arr.shape)
        self.dtype = np.dtype(arr.dtype.name)
        self.ndim = arr.ndim
        self.store_path = store_path
        self.node_path = node_path

    def _fetch(self, selection) -> np.ndarray:
        """Materialize *selection*; the async remote adapter overrides this."""
        return np.asarray(self._arr[selection])

    def __getitem__(self, selection):
        # zarrista treats an integer index like a length-1 slice, keeping the
        # axis; dask's fused getters rely on numpy semantics where integer
        # indices drop it. Normalize integers to slices and squeeze after.
        normalized, drop_axes, residual = _normalize_selection(self.shape, selection)
        result = self._fetch(normalized)
        if residual is not None:
            result = result[residual]
        if drop_axes:
            result = np.squeeze(result, axis=tuple(drop_axes))
        return result

    def __setitem__(self, selection, value):
        self._arr[selection] = _native_contiguous(value)


def _canonical_compressor(compressor) -> tuple[str, dict] | None:
    """Normalize any accepted compressor form to a ``(name, params)`` pair.

    Accepts a numcodecs codec object, a zarr v3 codec object, a bare codec
    name string, a numcodecs-style config dict (``{"id": ...}``), or a zarr
    v3 codec dict (``{"name": ..., "configuration": ...}``). Returns ``None``
    for ``None``.
    """
    if compressor is None:
        return None
    if isinstance(compressor, str):
        return compressor, {}
    if hasattr(compressor, "codec_id"):
        params = dict(compressor.get_config())
        return params.pop("id"), params
    if hasattr(compressor, "to_dict"):
        as_dict = compressor.to_dict()
        return as_dict["name"], dict(as_dict.get("configuration") or {})
    if isinstance(compressor, dict):
        params = dict(compressor)
        if "id" in params:
            return params.pop("id"), params
        if "name" in params:
            return params["name"], dict(params.get("configuration") or {})
    raise TypeError(
        f"Unsupported compressor specification: {compressor!r}. Pass a "
        "numcodecs codec, a zarr v3 codec, or their config dict forms."
    )


def _evolve_blosc_params(compressor, params: dict, itemsize: int) -> dict:
    """Resolve constructor-defaulted blosc typesize/shuffle from the dtype.

    zarr-python's ``BloscCodec`` serializes unset attrs as ``typesize=1`` /
    ``shuffle="bitshuffle"``, records which were defaulted in
    ``_tunable_attrs``, and evolves those from the dtype at write time.
    Mirror that so the stored metadata matches what zarr-python would write;
    explicitly chosen values are kept.
    """
    params = dict(params)
    tunable = getattr(compressor, "_tunable_attrs", None)
    if tunable is None:
        # Fallback for compressor forms without _tunable_attrs.
        if params.get("typesize") in (None, 1):
            params["typesize"] = itemsize
    else:
        if "typesize" in tunable:
            params["typesize"] = itemsize
        if "shuffle" in tunable:
            params["shuffle"] = "bitshuffle" if itemsize == 1 else "shuffle"
    return params


def _blosc_shuffle_int(value, itemsize: int = 4) -> int:
    if value is None or (not isinstance(value, str) and int(value) == -1):
        # numcodecs AUTOSHUFFLE / an unresolved zarr v3 default: bitshuffle
        # for single-byte dtypes, byte shuffle otherwise, matching how
        # zarr-python evolves the codec from the dtype at write time.
        return 2 if itemsize == 1 else 1
    if isinstance(value, str):
        return _BLOSC_SHUFFLE_TO_INT[value]
    return int(value)


def _compressor_to_v2_config(compressor, dtype: np.dtype) -> dict | None:
    """Map a compressor to the numcodecs config dict stored in ``.zarray``."""
    canonical = _canonical_compressor(compressor)
    if canonical is None:
        return None
    name, params = canonical
    if name == "blosc":
        params = _evolve_blosc_params(compressor, params, dtype.itemsize)
        return {
            "id": "blosc",
            "cname": params.get("cname", "lz4"),
            "clevel": params.get("clevel", 5),
            "shuffle": _blosc_shuffle_int(params.get("shuffle", 1), dtype.itemsize),
            "blocksize": params.get("blocksize", 0) or 0,
        }
    if name == "gzip":
        return {"id": "gzip", "level": params.get("level", 5)}
    if name == "zstd":
        return {"id": "zstd", "level": params.get("level", 3)}
    raise ValueError(
        f"Compressor {name!r} is not supported by the zarrista "
        "compatibility layer (supported: blosc, gzip, zstd)"
    )


def _compressor_to_zarrista_codec(compressor, dtype: np.dtype):
    """Map a compressor to a zarrista bytes-to-bytes codec (zarr format 3)."""
    from zarrista import codec as zarrista_codec

    canonical = _canonical_compressor(compressor)
    if canonical is None:
        return None
    name, params = canonical
    if name == "blosc":
        params = _evolve_blosc_params(compressor, params, dtype.itemsize)
        shuffle = _BLOSC_SHUFFLE_TO_STR[
            _blosc_shuffle_int(params.get("shuffle", 1), dtype.itemsize)
        ]
        return zarrista_codec.blosc(
            params.get("cname", "lz4"),
            params.get("clevel", 5),
            shuffle,
            typesize=params.get("typesize") or dtype.itemsize,
        )
    if name == "gzip":
        return zarrista_codec.gzip(params.get("level", 5))
    if name == "zstd":
        return zarrista_codec.zstd(
            params.get("level", 3), params.get("checksum", False)
        )
    raise ValueError(
        f"Compressor {name!r} is not supported by the zarrista "
        "compatibility layer (supported: blosc, gzip, zstd)"
    )


def _is_local_path(store) -> bool:
    """Whether *store* is a local directory path zarrista can target directly.

    True for ``str``/``pathlib.Path``/``os.PathLike`` targets that are neither
    remote URL strings nor ``.zip``/``.ozx`` archive paths (zarrista can only
    read zip archives); ``MutableMapping``s and store objects are excluded.
    """
    if not isinstance(store, (str, Path, os.PathLike)) or isinstance(
        store, MutableMapping
    ):
        return False
    target = os.fspath(store)
    if isinstance(target, str):
        # Imported lazily: from_ngff_zarr must stay importable without pulling
        # in the write stack this module belongs to.
        from .from_ngff_zarr import REMOTE_URL_SCHEMES

        if target.startswith(REMOTE_URL_SCHEMES):
            return False
    path = Path(target)
    return not (path.suffix.lower() == ".zip" or is_ozx_path(path))


_FILESYSTEM_STORE_REPR = re.compile(r"\AFilesystemStore\(path=(.*)\)\Z", re.DOTALL)


def _zarrista_filesystem_store_path(store) -> Path | None:
    """Root path of a zarrista ``FilesystemStore``, or ``None`` otherwise.

    zarrista's stores are pyo3 classes with no Python-visible attributes; the
    only channel for the root path is the round-trippable ``repr``
    (``FilesystemStore(path='...')``, quoted per Python's string ``repr``),
    parsed with ``ast.literal_eval``. Tests pin the format so upstream drift
    surfaces as a failure rather than a silently unresolvable store.
    """
    if _USE_JS:
        return None
    from zarrista.store import FilesystemStore

    if not isinstance(store, FilesystemStore):
        return None
    match = _FILESYSTEM_STORE_REPR.match(repr(store))
    if match is None:
        return None
    try:
        path = ast.literal_eval(match.group(1))
    except (ValueError, SyntaxError):
        return None
    return Path(path) if isinstance(path, str) else None


def resolve_store_path(store) -> Path | None:
    """Resolve *store* to the local directory path backing it, or ``None``.

    Accepts plain ``str``/``pathlib.Path``/``os.PathLike`` targets (e.g. the
    default ``config.cache_store``) and zarrista ``FilesystemStore`` handles.
    Returns ``None`` for anything with no local directory (in-memory mappings,
    remote URL strings, store objects, ...).
    """
    zarrista_path = _zarrista_filesystem_store_path(store)
    if zarrista_path is not None:
        return zarrista_path
    if isinstance(store, (str, Path, os.PathLike)) and not isinstance(
        store, MutableMapping
    ):
        target = os.fspath(store)
        if isinstance(target, str):
            from .from_ngff_zarr import REMOTE_URL_SCHEMES

            if target.startswith(REMOTE_URL_SCHEMES):
                return None
        return Path(target)
    return None


def normalize_store(store) -> Path:
    """Normalize *store* to a local directory path zarrista can target.

    Accepts ``str``/``pathlib.Path``/``os.PathLike`` directory paths and
    zarrista ``FilesystemStore`` handles. Raises ``TypeError`` for anything
    else (in-memory mappings, remote URL strings, zarr store objects, ...)
    and ``ValueError`` for zip targets, which zarrista can only read.
    """
    path = resolve_store_path(store)
    if path is None:
        raise TypeError(
            "ngff-zarr writes to local directory paths; got "
            f"{type(store).__name__}. Pass a str, pathlib.Path, or "
            "os.PathLike directory path (write to a local directory and "
            "upload afterwards for remote targets). In-memory mappings and "
            "zarr-python store objects are no longer accepted."
        )
    if path.suffix.lower() == ".zip" or is_ozx_path(path):
        raise ValueError(
            "zarrista cannot write into zip archives (.zip/.ozx). Write to a "
            "directory and zip it afterwards (see ngff_zarr.rfc9_zip)."
        )
    return path


def _retry_on_windows_sharing_violation(operation, cleanup=None):
    """Run *operation*, retrying the transient Windows sharing violation.

    ``os.replace`` swaps group documents in place. Windows denies access to
    the destination for the instant the swap takes, so a concurrent reader
    or writer of that path sees ``PermissionError`` where POSIX sees the old
    or new file. Retry briefly, then give up and let the error surface.
    """
    delay = 0.001
    for attempt in range(10):
        try:
            return operation()
        except PermissionError:
            if attempt == 9:
                if cleanup is not None:
                    cleanup()
                raise
            time.sleep(delay)
            delay = min(delay * 2, 0.05)
    return None


def _read_doc_text(doc: Path) -> str:
    """Read a zarr metadata document, tolerating a concurrent replace."""
    return _retry_on_windows_sharing_violation(doc.read_text)


def read_group_attributes(store, group_path=None, *, zarr_format: int) -> dict | None:
    """Attributes of the group at *group_path* within *store*.

    Returns ``None`` when no group node exists there and ``{}`` for a group
    with no attributes, so callers can distinguish "absent" from "empty"
    (the compat-layer equivalent of a zarr-python membership test plus
    ``attrs.asdict()``). Raises ``ValueError`` when the path holds an array
    node, mirroring zarr-python's refusal to open a group over an array.
    """
    path = normalize_store(store)
    if group_path is not None:
        parts = [p for p in str(group_path).split("/") if p not in ("", ".")]
        path = path.joinpath(*parts)
    if zarr_format == 2:
        if (path / ".zarray").exists():
            raise ValueError(f"An array node already exists at {path}")
        if not (path / ".zgroup").exists():
            return None
        doc = path / ".zattrs"
        if not doc.exists():
            return {}
        loaded = json.loads(_read_doc_text(doc))
        return loaded if isinstance(loaded, dict) else {}
    if zarr_format != 3:
        raise ValueError(f"Unsupported zarr format: {zarr_format}")
    doc = path / "zarr.json"
    if not doc.exists():
        return None
    loaded = json.loads(_read_doc_text(doc))
    if loaded.get("node_type") != "group":
        raise ValueError(f"An array node already exists at {path}")
    return dict(loaded.get("attributes") or {})


def has_consolidated_metadata(store, zarr_format: int) -> bool:
    """Whether the store at *store* carries consolidated metadata.

    Checks the root ``zarr.json`` for an inline ``consolidated_metadata``
    block (zarr format 3) or for a ``.zmetadata`` sidecar (format 2), so
    in-place metadata rewrites can refresh consolidation exactly when
    zarr-python would.
    """
    path = normalize_store(store)
    if zarr_format == 2:
        return (path / ".zmetadata").exists()
    if zarr_format != 3:
        raise ValueError(f"Unsupported zarr format: {zarr_format}")
    doc = path / "zarr.json"
    if not doc.exists():
        return False
    return "consolidated_metadata" in json.loads(doc.read_text())


def _existing_group_attributes(path: Path, zarr_format: int) -> dict:
    """Attributes of the group already at *path*, or ``{}`` when absent."""
    attributes = read_group_attributes(path, zarr_format=zarr_format)
    return {} if attributes is None else attributes


def _write_group_doc(path: Path, doc: dict) -> None:
    """Serialize *doc* to *path* atomically (temp file + rename).

    Group documents on shared ancestors (e.g. an HCS row group) can be read
    and rewritten by concurrent well/field writers; the atomic replace keeps
    readers from ever observing a truncated document.

    On Windows ``os.replace`` raises ``PermissionError`` when another writer
    or reader momentarily holds the destination open, so the replace is
    retried briefly. POSIX renames onto an open file without complaint.
    """
    tmp = path.with_name(f"{path.name}.{os.getpid()}-{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(doc, indent=4))
    _retry_on_windows_sharing_violation(
        lambda: os.replace(tmp, path),
        cleanup=lambda: tmp.unlink(missing_ok=True),
    )


def create_zarrista_group(
    path, attributes: dict | None, zarr_format: int, *, overwrite: bool = False
):
    """Create group metadata at *path* and return the opened zarrista group.

    zarrista has no group-create API, so the metadata documents are written
    directly: ``.zgroup`` + ``.zattrs`` for zarr format 2, ``zarr.json`` for
    format 3. With ``overwrite`` any existing content below *path* is removed
    first, matching ``zarr.open_group(mode="w")``; otherwise an existing
    group's attributes are preserved and updated with *attributes*, matching
    ``mode="a"`` followed by per-key attribute assignment. The returned
    ``zarrista.Group`` reads the documents back, hiding the hand-written JSON
    from callers.
    """
    path = normalize_store(path)
    if overwrite and path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)
    attributes = {
        **_existing_group_attributes(path, zarr_format),
        **(attributes or {}),
    }
    if zarr_format == 2:
        _write_group_doc(path / ".zgroup", {"zarr_format": 2})
        _write_group_doc(path / ".zattrs", attributes)
    elif zarr_format == 3:
        metadata = {
            "zarr_format": 3,
            "node_type": "group",
            "attributes": attributes,
        }
        _write_group_doc(path / "zarr.json", metadata)
    else:
        raise ValueError(f"Unsupported zarr format: {zarr_format}")
    if _USE_JS:
        return open_local_node(path, zarr_format=zarr_format)
    from zarrista import Group
    from zarrista.store import FilesystemStore

    return Group.open(FilesystemStore(path), "/")


def create_zarrista_subgroup(store, group_path, attributes: dict | None, zarr_format):
    """Create the group at *group_path* within the store at *store*.

    Missing ancestor groups along *group_path* are created with empty
    attributes, matching zarr-python's implicit-parent creation; an existing
    leaf group keeps its other attributes (see :func:`create_zarrista_group`).
    Returns the zarrista group for the leaf.
    """
    root = normalize_store(store)
    parts = [part for part in str(group_path).split("/") if part not in ("", ".")]
    if not parts:
        raise ValueError(f"Invalid group path: {group_path!r}")
    for depth in range(1, len(parts)):
        ancestor = root.joinpath(*parts[:depth])
        # Leave existing ancestors untouched so concurrent writers sharing
        # them (e.g. HCS wells in one row) never rewrite the same document.
        if read_group_attributes(ancestor, zarr_format=zarr_format) is None:
            create_zarrista_group(ancestor, None, zarr_format)
    return create_zarrista_group(root.joinpath(*parts), attributes, zarr_format)


def _normalize_array_metadata_doc(doc_path: Path, zarr_format: int, itemsize: int):
    """Rewrite a zarrista-written array metadata document for engine parity.

    zarrs' serialization differs from zarr-python's in ways that are spec-legal
    but break byte-level store equivalence: it stamps ``node_type`` into v2
    ``.zarray`` docs and a ``_zarrs`` provenance attribute into v3 docs, omits
    the always-materialized ``storage_transformers``/``attributes`` fields, and
    writes an explicit ``endian`` for the ``bytes`` codec even for single-byte
    dtypes (where zarr-python omits the configuration). Only the document is
    rewritten; the already-open zarrista array keeps its in-memory metadata.
    """

    def _strip_bytes_endian(codecs: list) -> None:
        for codec in codecs:
            if not isinstance(codec, dict):
                continue
            if codec.get("name") == "bytes":
                codec.pop("configuration", None)
            elif codec.get("name") == "sharding_indexed":
                # The inner chain encodes the same dtype; the index codecs
                # encode uint64 offsets and keep their endian.
                _strip_bytes_endian(codec.get("configuration", {}).get("codecs", []))

    doc = json.loads(doc_path.read_text())
    if zarr_format == 2:
        doc.pop("node_type", None)
        # zarrs stamps its provenance into a sibling ``.zattrs``; zarr-python
        # writes an empty one.
        zattrs_path = doc_path.with_name(".zattrs")
        zattrs = json.loads(zattrs_path.read_text()) if zattrs_path.exists() else {}
        zattrs.pop("_zarrs", None)
        zattrs_path.write_text(json.dumps(zattrs, indent=4))
    else:
        attributes = dict(doc.get("attributes") or {})
        attributes.pop("_zarrs", None)
        doc["attributes"] = attributes
        doc.setdefault("storage_transformers", [])
        if itemsize == 1:
            _strip_bytes_endian(doc.get("codecs", []))
    doc_path.write_text(json.dumps(doc, indent=4))


def _fill_scalar(dtype: np.dtype, fill_value) -> np.ndarray:
    """*fill_value* as a 0-d array of *dtype*; ``None`` is the dtype's zero."""
    if fill_value is None:
        return np.zeros((), dtype=dtype)
    return np.asarray(fill_value, dtype=dtype)


def _json_fill_value(fill_scalar: np.ndarray):
    """The ``fill_value`` JSON field: non-finite floats are spelled out."""
    value = fill_scalar.item()
    if isinstance(value, float) and not np.isfinite(value):
        return "NaN" if np.isnan(value) else ("Infinity" if value > 0 else "-Infinity")
    return value


def _v3_codec_config(compressor, dtype: np.dtype) -> dict | None:
    """Map a compressor to its zarr format 3 bytes-to-bytes codec document."""
    canonical = _canonical_compressor(compressor)
    if canonical is None:
        return None
    name, params = canonical
    if name == "blosc":
        params = _evolve_blosc_params(compressor, params, dtype.itemsize)
        configuration = {
            "cname": params.get("cname", "lz4"),
            "clevel": params.get("clevel", 5),
            "shuffle": _BLOSC_SHUFFLE_TO_STR[
                _blosc_shuffle_int(params.get("shuffle", 1), dtype.itemsize)
            ],
            "typesize": params.get("typesize") or dtype.itemsize,
            "blocksize": 0,
        }
    elif name == "gzip":
        configuration = {"level": params.get("level", 5)}
    elif name == "zstd":
        configuration = {
            "level": params.get("level", 3),
            "checksum": params.get("checksum", False),
        }
    else:
        raise ValueError(
            f"Compressor {name!r} is not supported by the zarrista "
            "compatibility layer (supported: blosc, gzip, zstd)"
        )
    return {"name": name, "configuration": configuration}


def _array_doc(
    shape: tuple[int, ...],
    dtype,
    chunks: int | tuple[int, ...],
    zarr_format: int,
    compressor=None,
    chunks_per_shard: int | tuple[int, ...] | None = None,
    dimension_names: tuple[str, ...] | None = None,
    dimension_separator: str = "/",
    compressors=None,
    shards: tuple[int, ...] | None = None,
    fill_value=None,
    attributes: dict | None = None,
    chunk_key_encoding: dict | None = None,
) -> dict:
    """The metadata document of a new array: ``.zarray`` or ``zarr.json``.

    Takes the array arguments of :func:`create_zarrista_array` and returns
    what zarrista writes for them, so the JS bridge on Pyodide stores the
    same document. Sharded format 3 arrays put the shard shape in the chunk
    grid and the chunk shape inside the ``sharding_indexed`` codec.
    """
    dtype = np.dtype(dtype)
    shape = tuple(int(s) for s in shape)
    if isinstance(chunks, int):
        chunks = (chunks,) * len(shape)
    chunks = tuple(int(c) for c in chunks)
    if len(chunks) != len(shape):
        raise ValueError(f"chunks must have {len(shape)} dimensions, got {chunks}")
    fill_scalar = _fill_scalar(dtype, fill_value)

    if zarr_format == 2:
        if chunks_per_shard is not None or shards is not None:
            raise ValueError("Sharding is only supported for zarr format 3")
        if dimension_names is not None:
            raise ValueError("dimension_names requires zarr format 3")
        if compressors is not None:
            raise ValueError(
                "compressors (a zarr v3 codec chain) requires zarr format 3; "
                "pass a single compressor for zarr format 2"
            )
        if chunk_key_encoding is not None:
            raise ValueError(
                "chunk_key_encoding requires zarr format 3; pass "
                "dimension_separator for zarr format 2"
            )
        return {
            "zarr_format": 2,
            "shape": list(shape),
            "chunks": list(chunks),
            "dtype": dtype.str,
            "compressor": _compressor_to_v2_config(compressor, dtype),
            "fill_value": _json_fill_value(fill_scalar),
            "order": "C",
            "filters": None,
            "dimension_separator": dimension_separator,
        }

    if zarr_format != 3:
        raise ValueError(f"Unsupported zarr format: {zarr_format}")

    # ngff-zarr's dtype normalization also yields valid zarr v3 dtype names.
    from .to_ngff_zarr import _numpy_to_zarr_dtype

    if shards is not None:
        if chunks_per_shard is not None:
            raise ValueError("Pass either chunks_per_shard or shards, not both")
        shards = tuple(int(s) for s in shards)
        if len(shards) != len(shape):
            raise ValueError(f"shards must have {len(shape)} dimensions, got {shards}")
        grid_chunk_shape = shards
    elif chunks_per_shard is None:
        grid_chunk_shape = chunks
    else:
        if isinstance(chunks_per_shard, int):
            chunks_per_shard = (chunks_per_shard,) * len(shape)
        if len(chunks_per_shard) != len(shape):
            raise ValueError(
                f"chunks_per_shard must have {len(shape)} dimensions, "
                f"got {chunks_per_shard}"
            )
        grid_chunk_shape = tuple(c * int(f) for c, f in zip(chunks, chunks_per_shard))

    if compressors is not None:
        codecs = [
            codec
            for codec in (_v3_codec_config(entry, dtype) for entry in compressors)
            if codec is not None
        ]
    else:
        codec = _v3_codec_config(compressor, dtype)
        codecs = [codec] if codec is not None else []
    # zarr-python omits the bytes codec's endian for single-byte dtypes.
    little_endian = {"name": "bytes", "configuration": {"endian": "little"}}
    chain = [little_endian if dtype.itemsize > 1 else {"name": "bytes"}, *codecs]
    # Any shard request shards, even one whose shard equals the chunk: the
    # writer's shard resolver collapses shards onto small pyramid levels.
    if chunks_per_shard is not None or shards is not None:
        chain = [
            {
                "name": "sharding_indexed",
                "configuration": {
                    "chunk_shape": list(chunks),
                    "codecs": chain,
                    "index_codecs": [little_endian, {"name": "crc32c"}],
                    "index_location": "end",
                },
            }
        ]
    doc = {
        "zarr_format": 3,
        "node_type": "array",
        "shape": list(shape),
        "data_type": _numpy_to_zarr_dtype(dtype),
        "chunk_grid": {
            "name": "regular",
            "configuration": {"chunk_shape": list(grid_chunk_shape)},
        },
        "chunk_key_encoding": chunk_key_encoding
        or {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": _json_fill_value(fill_scalar),
        "codecs": chain,
        "attributes": dict(attributes or {}),
    }
    if dimension_names is not None:
        doc["dimension_names"] = list(dimension_names)
    doc["storage_transformers"] = []
    return doc


def create_zarrista_array(
    path,
    name: str,
    shape: tuple[int, ...],
    dtype,
    chunks: int | tuple[int, ...],
    zarr_format: int,
    compressor=None,
    chunks_per_shard: int | tuple[int, ...] | None = None,
    dimension_names: tuple[str, ...] | None = None,
    dimension_separator: str = "/",
    compressors=None,
    shards: tuple[int, ...] | None = None,
    fill_value=None,
    attributes: dict | None = None,
    chunk_key_encoding: dict | None = None,
):
    """Create a zarr array under the store at *path* and return it.

    *name* is the array's path within the store (e.g. ``"0"``). *compressor*
    accepts the same forms as ngff-zarr's writer: a numcodecs codec, a zarr
    v3 codec, or their config dicts; ``None`` means no compression.
    *compressors* (format 3 only) is an ordered sequence of bytes-to-bytes
    codecs written after the ``bytes`` codec; it overrides *compressor*, and
    an empty sequence means no compression. Sharding (format 3 only) is
    requested either via ``chunks_per_shard`` — an int or per-dimension tuple
    of chunks per shard, matching ``to_ngff_zarr`` — or via ``shards``, the
    explicit outer shard shape whose subchunks are *chunks*. *fill_value*
    ``None`` means the dtype's zero, matching zarr-python. *attributes* are
    the array's user attributes. *chunk_key_encoding* (format 3 only) is the
    zarr v3 metadata form (e.g. ``{"name": "v2", "configuration":
    {"separator": "/"}}``), used by in-place v2->v3 upgrades to keep existing
    chunk keys resolvable. The metadata is stored immediately; the returned
    ``zarrista.Array`` is ready for chunk writes.
    """
    if _USE_JS:
        from ._js_zarr import create_js_array

        return create_js_array(
            path,
            name,
            shape,
            dtype,
            chunks,
            zarr_format,
            compressor,
            chunks_per_shard,
            dimension_names,
            dimension_separator,
            compressors,
            shards,
            fill_value,
            attributes,
            chunk_key_encoding,
        )
    path = normalize_store(path)
    path.mkdir(parents=True, exist_ok=True)
    node_path = "/" + str(name).strip("/")
    dtype = np.dtype(dtype)
    doc = _array_doc(
        shape,
        dtype,
        chunks,
        zarr_format,
        compressor,
        chunks_per_shard,
        dimension_names,
        dimension_separator,
        compressors,
        shards,
        fill_value,
        attributes,
        chunk_key_encoding,
    )

    from zarrista import Array, ArrayBuilder, ChunkGrid, DataType, FillValue
    from zarrista.store import FilesystemStore

    store = FilesystemStore(path)

    if zarr_format == 2:
        arr = Array.from_metadata(doc, store, node_path)
        arr.store_metadata()
        node_dir = path.joinpath(*node_path.strip("/").split("/"))
        _normalize_array_metadata_doc(node_dir / ".zarray", zarr_format, dtype.itemsize)
        if attributes:
            zattrs_path = node_dir / ".zattrs"
            merged = {**json.loads(zattrs_path.read_text()), **attributes}
            zattrs_path.write_text(json.dumps(merged, indent=4))
        return arr

    grid = ChunkGrid.regular(
        doc["shape"], chunk_shape=doc["chunk_grid"]["configuration"]["chunk_shape"]
    )
    data_type = DataType.from_string(doc["data_type"])
    fill_scalar = _fill_scalar(dtype, fill_value)
    builder = ArrayBuilder(
        grid, data_type, FillValue(_native_contiguous(fill_scalar).tobytes())
    )
    sharding = doc["codecs"][0]
    if sharding["name"] == "sharding_indexed":
        builder = builder.subchunk_shape(sharding["configuration"]["chunk_shape"])
    if chunk_key_encoding is not None:
        from zarrista import ChunkKeyEncoding

        builder = builder.chunk_key_encoding(
            ChunkKeyEncoding.from_metadata(chunk_key_encoding)
        )
    if attributes:
        builder = builder.attrs(dict(attributes))
    if compressors is not None:
        codecs = [
            codec
            for codec in (
                _compressor_to_zarrista_codec(entry, dtype) for entry in compressors
            )
            if codec is not None
        ]
    else:
        codec = _compressor_to_zarrista_codec(compressor, dtype)
        codecs = [codec] if codec is not None else []
    if codecs:
        builder = builder.compressors(codecs)
    if dimension_names is not None:
        builder = builder.dimension_names(list(dimension_names))
    arr = builder.create(store, node_path)
    _normalize_array_metadata_doc(
        path.joinpath(*node_path.strip("/").split("/"), "zarr.json"),
        zarr_format,
        dtype.itemsize,
    )
    return arr


def write_dask_array(darr, zarrista_array, region=None) -> None:
    """Write dask array *darr* into an existing zarrista array.

    Writes are chunk-aligned: *darr* is rechunked to the target's write
    granularity (the shard shape for sharded arrays) so concurrent block
    writes never touch the same stored chunk, then streamed with
    ``dask.array.store``. A *region* (tuple of slices) selects the target
    subset and should be aligned to the same granularity. Empty arrays
    (a zero-length dimension) are a no-op.
    """
    darr = dask.array.asarray(darr)
    if darr.size == 0:
        return
    if _USE_JS:  # a JsArrayAdapter is dask's target itself
        write_chunks, target = zarrista_array.write_chunks, zarrista_array
    else:
        write_chunks = tuple(zarrista_array.chunk_shape([0] * zarrista_array.ndim))
        target = _ZarristaArrayAdapter(zarrista_array)
    if darr.chunksize != write_chunks:
        darr = darr.rechunk(write_chunks)
    if _USE_JS:
        from . import _js_pool

        pool = _js_pool.pool()
        if pool is not None:
            _js_pool.store_on_pool(pool, darr, target, region)
            return
    store_kwargs = {"lock": False}
    if region is not None:
        store_kwargs["regions"] = region
    dask.array.store(darr, target, **store_kwargs)


def _zarrs_compatible_zarray(zarray: bytes | None) -> dict | None:
    """The ``.zarray`` document *zarray* respelled so zarrs accepts it, or
    ``None`` when it is absent, unreadable or needs no respelling.

    numcodecs' gzip takes ``level: -1``, zlib's default level 6, while zarrs
    only accepts 0-9. The level does not change decoding, and 6 is what -1
    compresses a write with.
    """
    if zarray is None:
        return None
    try:
        doc = json.loads(zarray)
    except ValueError:
        return None
    compressor = doc.get("compressor") if isinstance(doc, dict) else None
    if not (
        isinstance(compressor, dict)
        and compressor.get("id") == "gzip"
        and compressor.get("level") == -1
    ):
        return None
    doc["compressor"] = {**compressor, "level": 6}
    return doc


def _open_sync_array(store, node_path: str, zarray):
    """``Array.open``, retried on the respelled ``.zarray`` that *zarray*
    returns when zarrs rejects the stored one (see
    :func:`_zarrs_compatible_zarray`)."""
    from zarrista import Array
    from zarrista.exceptions import ArrayCreateError

    try:
        return Array.open(store, node_path)
    except ArrayCreateError:
        doc = _zarrs_compatible_zarray(zarray())
        if doc is None:
            raise
        return Array.from_metadata(doc, store, node_path)


def open_zarrista_array(path, component: str | None = None):
    """Open the existing array at *component* within the store at *path*.

    Returns the raw ``zarrista.Array``, ready for region ``__setitem__``
    writes into an already-created array (either zarr format). Write input
    must be C-contiguous; :class:`_ZarristaArrayAdapter` or
    :func:`write_dask_array` handle that for adapter-mediated writes.
    """
    path = normalize_store(path)
    if _USE_JS:
        from ._js_zarr import JsZarrStore, open_js_array

        node = str(component).strip("/") if component else ""
        return open_js_array(JsZarrStore(path), node or None, path, node)
    from zarrista.store import FilesystemStore

    node_path = "/" + str(component).strip("/") if component else "/"
    doc_path = path.joinpath(*node_path.strip("/").split("/"), ".zarray")
    return _open_sync_array(
        FilesystemStore(path),
        node_path,
        lambda: doc_path.read_bytes() if doc_path.is_file() else None,
    )


def is_zarrista_array(obj) -> bool:
    """Whether *obj* is a raw ``zarrista.Array`` handle."""
    if _USE_JS:
        return False
    from zarrista import Array

    return isinstance(obj, Array)


def zarrista_array_to_dask(
    arr, store_path: Path | None = None, node_path: str | None = None
) -> dask.array.Array:
    """Wrap zarrista ``Array`` *arr* as a lazy dask array.

    Chunks follow the stored chunk grid, using the subchunk (inner chunk)
    shape for sharded arrays so reads stay at the efficient granularity.
    *store_path* and *node_path* name the array's place in a local store
    (see :class:`_ZarristaArrayAdapter`).
    """
    if arr.is_sharded:
        chunks = tuple(arr.subchunk_shape)
    else:
        chunks = tuple(arr.chunk_shape([0] * arr.ndim))
    return dask.array.from_array(
        _ZarristaArrayAdapter(arr, store_path, node_path), chunks=chunks
    )


def open_zarrista_lazy(path, component: str | None = None) -> dask.array.Array:
    """Open the array at *component* within *path* as a lazy dask array."""
    path = normalize_store(path)
    node_path = str(component).strip("/") if component else ""
    arr = open_zarrista_array(path, component)
    if _USE_JS:
        return arr.to_dask()
    return zarrista_array_to_dask(arr, path, node_path)


def open_ozx_store(path):
    """Store handle for reading the zip archive (``.ozx``/``.zip``) at *path*.

    A :class:`~.rfc9_zip.ZipReadStore`: metadata and group navigation go
    through the pure-Python mapping reader while pixel data reads through
    zarrista's native zip store (see :func:`open_zip_lazy`).
    """
    return ZipReadStore(path)


def open_zip_lazy(store: ZipReadStore, component: str | None = None):
    """Open the array at *component* within zip-archive *store* lazily.

    Routes through zarrista's read-only zip store rather than the mapping
    reader because ``.ozx`` archives hold sharded zarr v3 arrays by default,
    which only zarrista can decode. The node path combines the store's
    prefix (HCS well/field views) with *component*.
    """
    if _USE_JS:
        from ._js_zarr import JsZarrStore, open_js_lazy

        # The mapping resolves keys under its own prefix. shortcut: a range
        # read of a zip member decompresses the whole member (_PyStore.read),
        # two reads per chunk of a sharded array; stream members with
        # ZipFile.open().seek() if .ozx reads on Pyodide turn out slow.
        return open_js_lazy(JsZarrStore(store), component)
    from zarrista.store import FilesystemStore, ZipStore

    zip_store = ZipStore(FilesystemStore(store.path.parent), store.path.name)
    parts = [
        part
        for source in (store.prefix, component)
        if source
        for part in str(source).split("/")
        if part not in ("", ".")
    ]
    # The mapping resolves keys under its own prefix.
    zarray_key = posixpath.join(str(component or "").strip("/"), ".zarray")
    arr = _open_sync_array(
        zip_store, "/" + "/".join(parts), lambda: store.get(zarray_key)
    )
    return zarrista_array_to_dask(arr)


def _is_bytes_mapping(store) -> bool:
    """Whether *store* is a key-to-bytes mapping for the pure-Python reader.

    ``str``/``Path`` are excluded even though paths are iterable: only real
    mapping objects (plain dicts, zip-archive views, tifffile's aszarr store)
    go through :mod:`._v2_store_reader`.
    """
    return isinstance(store, Mapping) and not isinstance(
        store, (str, Path, os.PathLike)
    )


def open_lazy_array(store, component: str | None = None) -> dask.array.Array:
    """Open the array at *component* within *store* as a lazy dask array.

    The single read-dispatch point: zip-archive views read pixels through
    zarrista's zip store, remote store handles through zarrista's async API
    over obstore, other bytes mappings go through the pure-Python store
    reader (either zarr format), and local paths through zarrista. Any other
    store object raises ``TypeError``.
    """
    if _USE_JS:
        from ._js_zarr import JsZarrStore, open_js_lazy

        if isinstance(store, JsZarrStore):
            return open_js_lazy(store, component)
    if isinstance(store, ZipReadStore):
        return open_zip_lazy(store, component)
    from ._remote_reader import RemoteZarrStore, open_remote_lazy

    if isinstance(store, RemoteZarrStore):
        return open_remote_lazy(store, component)
    if _is_bytes_mapping(store):
        from ._v2_store_reader import open_store_array

        return open_store_array(store, component).to_dask()
    if _is_local_path(store):
        return open_zarrista_lazy(store, component)
    raise TypeError(
        "ngff-zarr reads from local directory paths, remote URL strings, "
        f"zip archive paths, and key-to-bytes mappings; got "
        f"{type(store).__name__}. Pass a path instead of a zarr-python "
        "store object."
    )


def _load_local_doc(doc_path: Path) -> dict:
    loaded = json.loads(doc_path.read_text())
    return loaded if isinstance(loaded, dict) else {}


def _local_node_document(dirpath: Path, zarr_format: int) -> tuple[str, dict] | None:
    """``(node_type, metadata document)`` for the node at *dirpath*.

    Returns ``None`` when no node of *zarr_format* exists there. For format 2
    an array wins when both ``.zarray`` and ``.zgroup`` are present, matching
    zarr-python.
    """
    if zarr_format == 3:
        doc_path = dirpath / "zarr.json"
        if not doc_path.exists():
            return None
        doc = _load_local_doc(doc_path)
        node_type = doc.get("node_type")
        return (node_type, doc) if node_type in ("array", "group") else None
    if zarr_format != 2:
        raise ValueError(f"Unsupported zarr format: {zarr_format}")
    if (dirpath / ".zarray").exists():
        return "array", _load_local_doc(dirpath / ".zarray")
    if (dirpath / ".zgroup").exists():
        return "group", _load_local_doc(dirpath / ".zgroup")
    return None


def _local_node_attrs(dirpath: Path, doc: dict, zarr_format: int) -> AttrsDict:
    """User attributes for the node at *dirpath* (``.zattrs`` or inline)."""
    if zarr_format == 2:
        attrs_path = dirpath / ".zattrs"
        attrs = _load_local_doc(attrs_path) if attrs_path.exists() else {}
    else:
        attrs = doc.get("attributes") or {}
    return AttrsDict(attrs if isinstance(attrs, dict) else {})


class LocalZarrArray:
    """Handle for an array node within a local directory store.

    Exposes the node's ``shape``, ``dtype``, ``chunks`` and ``attrs``, numpy
    style ``[]`` reads and writes through zarrista, and :meth:`to_dask` for
    lazy pixel access. A write lands on the stored chunks it covers, so a
    producer filling a store created with ``metadata_only=True`` needs no
    lock while its regions follow the chunk grid.
    """

    def __init__(self, store_root: Path, path: str, zarr_format: int, doc: dict):
        self._store_root = store_root
        self.path = path
        self.zarr_format = zarr_format
        self.shape = tuple(int(s) for s in doc.get("shape", ()))
        self.ndim = len(self.shape)
        dirpath = store_root.joinpath(*path.split("/")) if path else store_root
        self.attrs = _local_node_attrs(dirpath, doc, zarr_format)
        self.dimension_names = doc.get("dimension_names")
        self._adapter: _ZarristaArrayAdapter | None = None

    def _array(self) -> _ZarristaArrayAdapter:
        if self._adapter is None:
            arr = open_zarrista_array(self._store_root, self.path or None)
            if _USE_JS:
                self._adapter = arr
            else:
                self._adapter = _ZarristaArrayAdapter(arr, self._store_root, self.path)
        return self._adapter

    @property
    def dtype(self) -> np.dtype:
        return self._array().dtype

    @property
    def chunks(self) -> tuple[int, ...]:
        """The stored chunk grid, the inner chunk shape of a sharded array."""
        if _USE_JS:
            return self._array().chunks
        arr = self._array()._arr
        if arr.is_sharded:
            return tuple(int(c) for c in arr.subchunk_shape)
        return tuple(int(c) for c in arr.chunk_shape([0] * arr.ndim))

    def __getitem__(self, selection) -> np.ndarray:
        return self._array()[selection]

    def __setitem__(self, selection, value) -> None:
        normalized, dropped, residual = _normalize_selection(self.shape, selection)
        if residual is not None:
            raise NotImplementedError(
                "writing through a stepped slice is not supported: write the unit-step region"
            )
        region = tuple(
            len(range(*index.indices(size)))
            for index, size in zip(normalized, self.shape)
        )
        # numpy semantics for the value: an integer index drops its axis, a
        # scalar or a smaller array broadcasts over the region.
        numpy_shape = tuple(
            size for axis, size in enumerate(region) if axis not in dropped
        )
        value = np.asarray(value).astype(self.dtype, copy=False)
        value = np.broadcast_to(value, numpy_shape).reshape(region)
        self._array()[normalized] = value

    def to_dask(self) -> dask.array.Array:
        return open_zarrista_lazy(self._store_root, self.path or None)


class LocalZarrGroup:
    """Read-only handle for a group node within a local directory store.

    Provides the slice of the zarr-python ``Group`` surface the read path
    uses -- ``attrs`` (a dict with ``asdict()``), ``__contains__`` /
    ``__getitem__`` path navigation, and ``keys()`` -- backed by direct
    metadata-document reads (``.zgroup``/``.zattrs`` for zarr format 2,
    ``zarr.json`` for format 3). Child arrays open their pixel data lazily
    through zarrista.
    """

    def __init__(self, store_root: Path, path: str, zarr_format: int, doc: dict):
        self._store_root = store_root
        self.path = path
        self.zarr_format = zarr_format
        dirpath = store_root.joinpath(*path.split("/")) if path else store_root
        self._dirpath = dirpath
        self.attrs = _local_node_attrs(dirpath, doc, zarr_format)

    def _child_path(self, name) -> str:
        child = "/".join(p for p in str(name).split("/") if p not in ("", "."))
        return f"{self.path}/{child}" if self.path else child

    def __getitem__(self, name):
        child_path = self._child_path(name)
        node = open_local_node(
            self._store_root, child_path, zarr_format=self.zarr_format
        )
        if node is None:
            raise KeyError(child_path)
        return node

    def __contains__(self, name) -> bool:
        try:
            self[name]
        except KeyError:
            return False
        return True

    def keys(self) -> list[str]:
        """Names of all immediate child nodes (arrays and groups), sorted."""
        if not self._dirpath.is_dir():
            return []
        return sorted(
            child.name
            for child in self._dirpath.iterdir()
            if child.is_dir()
            and _local_node_document(child, self.zarr_format) is not None
        )


def open_local_node(store, node_path=None, *, zarr_format: int):
    """Open the node at *node_path* within the local directory store *store*.

    The compat-layer read equivalent of ``zarr.open``: metadata documents are
    read directly from the filesystem, no zarr-python involved. Returns a
    :class:`LocalZarrGroup` or :class:`LocalZarrArray`, or ``None`` when no
    node of *zarr_format* exists at that path.
    """
    root = normalize_store(store)
    parts = [p for p in str(node_path or "").split("/") if p not in ("", ".")]
    path = "/".join(parts)
    found = _local_node_document(root.joinpath(*parts), zarr_format)
    if found is None:
        return None
    node_type, doc = found
    if node_type == "array":
        return LocalZarrArray(root, path, zarr_format, doc)
    return LocalZarrGroup(root, path, zarr_format, doc)


def _warn_unused_storage_options(storage_options: dict | None) -> None:
    """Pyodide fetches with zarrita's FetchStore, which takes no options."""
    if storage_options:
        import warnings

        warnings.warn(
            "storage_options are ignored on Pyodide: URLs are fetched as-is",
            stacklevel=3,
        )


def _remote_handle(store, storage_options: dict | None):
    """A handle on ``store``'s remote backend, or ``None`` when it has none.

    The reader's own rule (``from_ome_zarr``): a URL string, or a handle
    already built around one. A zarr-python ``FsspecStore`` wrapping a URL is
    neither -- its ``str()`` is a repr rather than the URL obstore would be
    given -- and the reader does not route one here either, so it keeps the
    local path it has today.
    """
    from ._remote_reader import RemoteZarrStore, remote_read_available
    from .from_ngff_zarr import REMOTE_URL_SCHEMES, _remote_backend_import_error

    if _USE_JS:
        from ._js_zarr import JsZarrStore

        if isinstance(store, JsZarrStore):
            return store
        if isinstance(store, str) and store.startswith(REMOTE_URL_SCHEMES):
            _warn_unused_storage_options(storage_options)
            return JsZarrStore(store)
        return None
    if isinstance(store, RemoteZarrStore):
        return store
    if isinstance(store, str) and store.startswith(REMOTE_URL_SCHEMES):
        if not remote_read_available():
            raise _remote_backend_import_error(store, None)
        return RemoteZarrStore(store, storage_options=storage_options)
    return None


def open_array(store, path: str | None = None, storage_options: dict | None = None):
    """Open the array at ``path`` within ``store``.

    The handle reads and writes regions through zarrista and needs no other
    Zarr library: ``to_ome_zarr(..., metadata_only=True)`` creates the arrays
    of a store, and this opens one of them for a producer to fill. The node
    is looked up as zarr format 3 first, then format 2.

    A URL (http(s), S3, GCS, Azure) is opened through the same async engine
    ``from_ome_zarr`` reads it with, and comes back read-only: writing a region
    needs a local directory store. ``storage_options`` is passed to that
    engine, fsspec-style names included.
    """
    remote = _remote_handle(store, storage_options)
    if remote is not None and _USE_JS:
        from ._js_zarr import open_js_array

        try:
            return open_js_array(remote, path)
        except (KeyError, OSError) as error:
            raise FileNotFoundError(f"No array at '{path}' in '{remote}'.") from error
    if remote is not None:
        from ._remote_reader import RemoteZarrArray, open_remote_node

        node = open_remote_node(remote, path)
        if node is None:
            raise FileNotFoundError(f"No array at '{path}' in '{remote}'.")
        if not isinstance(node, RemoteZarrArray):
            raise ValueError(f"'{path}' in '{remote}' is a group, not an array.")
        return node
    for zarr_format in (3, 2):
        node = open_local_node(store, path, zarr_format=zarr_format)
        if node is None:
            continue
        if isinstance(node, LocalZarrArray):
            return node
        raise ValueError(
            f"'{path}' in '{normalize_store(store)}' is a group, not an array."
        )
    raise FileNotFoundError(f"No array at '{path}' in '{normalize_store(store)}'.")


def consolidate_metadata(path, zarr_format: int) -> None:
    """Write consolidated metadata for the store at *path*.

    zarrista cannot write zarr format 2 consolidated metadata, so
    ``.zmetadata`` is hand-written by aggregating the per-node JSON documents
    (what OME-Zarr 0.4 stores carry). Format 3 consolidation is likewise
    hand-inlined into the root ``zarr.json``: routing it through zarrista's
    consolidation API would re-serialize the child documents with zarrs
    conventions (e.g. the bare-string shorthand for configuration-less codecs)
    that zarr-python's reader rejects, so the raw documents are embedded
    verbatim instead, matching ``zarr.consolidate_metadata``.
    """

    def _empty_consolidated() -> dict:
        # zarr-python's consolidation marks every non-root child group entry
        # as (vacuously) consolidated; mirror it so consolidated output is
        # indistinguishable from zarr-python's.
        return {"kind": "inline", "must_understand": False, "metadata": {}}

    path = normalize_store(path)
    if zarr_format == 2:
        metadata = {}
        for doc in sorted(path.rglob(".z*")):
            if doc.name not in (".zgroup", ".zattrs", ".zarray"):
                continue
            key = doc.relative_to(path).as_posix()
            entry = json.loads(doc.read_text())
            if doc.name == ".zarray":
                # zarrs stamps a non-standard node_type into v2 array
                # metadata; zarr-python's consolidation drops it.
                entry.pop("node_type", None)
            elif doc.name == ".zgroup" and key != ".zgroup":
                entry["consolidated_metadata"] = _empty_consolidated()
            metadata[key] = entry
        consolidated = {"metadata": metadata, "zarr_consolidated_format": 1}
        (path / ".zmetadata").write_text(json.dumps(consolidated, indent=4))
    elif zarr_format == 3:
        metadata = {}
        for doc in sorted(path.rglob("zarr.json")):
            if doc == path / "zarr.json":
                continue
            key = doc.parent.relative_to(path).as_posix()
            entry = json.loads(doc.read_text())
            # zarr-python's consolidation re-serializes entries through its
            # metadata model, which always materializes these optional fields.
            entry.setdefault("attributes", {})
            if entry.get("node_type") == "group":
                entry["consolidated_metadata"] = _empty_consolidated()
            else:
                entry.setdefault("storage_transformers", [])
            metadata[key] = entry
        root_doc = json.loads((path / "zarr.json").read_text())
        root_doc["consolidated_metadata"] = {
            "kind": "inline",
            "must_understand": False,
            "metadata": metadata,
        }
        (path / "zarr.json").write_text(json.dumps(root_doc, indent=4))
    else:
        raise ValueError(f"Unsupported zarr format: {zarr_format}")
