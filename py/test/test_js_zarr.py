# SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC
# SPDX-License-Identifier: MIT
"""The Pyodide bridge's pure-Python parts; the JS half runs in test/pyodide."""

import asyncio
import hashlib
import importlib
import inspect
import json
import sys
import types
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cloudpickle
import dask.array as da
import numpy as np
import pytest
from dask.array.core import getter
from ngff_zarr import (
    Methods,
    PlateWell,
    Well,
    WellImage,
    _itkwasm_pipelines,
    _js_pool,
    _js_zarr,
    _zarrista_utils,
    hcs,
    to_multiscales,
)
from ngff_zarr._js_zarr import (
    TYPED_ARRAYS,
    JsArrayAdapter,
    JsZarrStore,
    _array_layout,
    _block_on,
    _PyStore,
)
from ngff_zarr._zarrista_utils import (
    LocalZarrGroup,
    _array_doc,
    create_zarrista_array,
    create_zarrista_subgroup,
    open_array,
    open_lazy_array,
    open_local_node,
    open_zarrista_array,
    open_zarrista_lazy,
    write_dask_array,
)
from ngff_zarr.config import config
from ngff_zarr.rfc9_zip import ZipReadStore
from ngff_zarr.to_ngff_zarr import _numpy_to_zarr_dtype, _prep_for_write

pytest.importorskip("zarrista")

SHAPE = (4, 6, 8)
CHUNKS = (2, 3, 4)
DOC_CASES = {
    "u16_blosc": {
        "dtype": "uint16",
        "zarr_format": 3,
        "compressor": {"id": "blosc", "cname": "lz4", "clevel": 5, "shuffle": 1},
    },
    "u8_blosc_sharded_dims": {
        "dtype": "uint8",
        "zarr_format": 3,
        "compressor": {"id": "blosc"},
        "chunks_per_shard": 2,
        "dimension_names": ("z", "y", "x"),
    },
    "u8_shards": {"dtype": "uint8", "zarr_format": 3, "shards": (4, 6, 8)},
    # A shard equal to the chunk is still sharded (the writer collapses shards
    # onto small pyramid levels).
    "u8_one_chunk_shards": {"dtype": "uint8", "zarr_format": 3, "chunks_per_shard": 1},
    "f32_zstd_fill": {
        "dtype": "float32",
        "zarr_format": 3,
        "compressor": {"id": "zstd"},
        "fill_value": 1.5,
    },
    "f32_nan_fill": {"dtype": "float32", "zarr_format": 3, "fill_value": np.nan},
    "f32_nan_fill_v2": {"dtype": "float32", "zarr_format": 2, "fill_value": np.nan},
    "i64_gzip": {"dtype": "int64", "zarr_format": 3, "compressor": {"id": "gzip"}},
    "u16_chain": {
        "dtype": "uint16",
        "zarr_format": 3,
        "compressors": [{"id": "gzip", "level": 2}],
    },
    "bool_none": {"dtype": "bool", "zarr_format": 3},
    "u8_cke_attrs": {
        "dtype": "uint8",
        "zarr_format": 3,
        "attributes": {"k": [1, 2]},
        "chunk_key_encoding": {"name": "v2", "configuration": {"separator": "/"}},
    },
    "u16_v2_blosc": {
        "dtype": "uint16",
        "zarr_format": 2,
        "compressor": {"id": "blosc"},
    },
    "u16_v2_none_sep": {
        "dtype": "uint16",
        "zarr_format": 2,
        "dimension_separator": ".",
    },
}


@pytest.mark.parametrize("case", DOC_CASES.values(), ids=list(DOC_CASES))
def test_array_doc_is_what_zarrista_writes(tmp_path, case):
    create_zarrista_array(tmp_path, "a", SHAPE, chunks=CHUNKS, **case)
    doc_name = "zarr.json" if case["zarr_format"] == 3 else ".zarray"
    written = json.loads((tmp_path / "a" / doc_name).read_text())

    assert _array_doc(SHAPE, chunks=CHUNKS, **case) == written


BAD_DOC_ARGS = {
    "chunks_rank": ({"chunks": (2, 3)}, "chunks must have 3 dimensions"),
    "v2_sharded": ({"zarr_format": 2, "chunks_per_shard": 2}, "only supported for"),
    "v2_dims": ({"zarr_format": 2, "dimension_names": "zyx"}, "requires zarr format 3"),
    "v2_chain": ({"zarr_format": 2, "compressors": []}, "requires zarr format 3"),
    "v2_cke": ({"zarr_format": 2, "chunk_key_encoding": {}}, "requires zarr format 3"),
    "format": ({"zarr_format": 4}, "Unsupported zarr format"),
    "both_shards": ({"shards": SHAPE, "chunks_per_shard": 1}, "not both"),
    "shards_rank": ({"shards": (4, 6)}, "shards must have 3 dimensions"),
    "cps_rank": ({"chunks_per_shard": (1, 1)}, "chunks_per_shard must have 3"),
    "codec": ({"compressor": {"id": "lzma"}}, "not supported by the zarrista"),
}


@pytest.mark.parametrize("args", BAD_DOC_ARGS.values(), ids=list(BAD_DOC_ARGS))
def test_array_doc_rejects_bad_arguments(args):
    kwargs, message = args
    kwargs = {"dtype": "uint8", "zarr_format": 3, "chunks": CHUNKS, **kwargs}

    with pytest.raises(ValueError, match=message):
        _array_doc(SHAPE, **kwargs)


def test_array_doc_broadcasts_an_int_chunk():
    doc = _array_doc(SHAPE, "uint8", 2, 3)

    assert doc["chunk_grid"]["configuration"]["chunk_shape"] == [2, 2, 2]


def test_py_store_js_face(tmp_path, monkeypatch):
    # Uint8Array needs Pyodide; the JS face is the dispatch around read/write.
    monkeypatch.setattr(_js_zarr, "_uint8array", bytes)
    store = _PyStore(tmp_path)
    store.set("/k", SimpleNamespace(to_bytes=lambda: b"abcdef"))

    assert store.get("/k") == b"abcdef"
    assert store.get("/missing") is None
    assert store.getRange("/k", SimpleNamespace(offset=1, length=2)) == b"bc"
    assert store.getRange("/k", SimpleNamespace(suffixLength=2)) == b"ef"
    assert store.getRange("/missing", SimpleNamespace(suffixLength=2)) is None


@pytest.mark.parametrize("kind", ["path", "mapping"])
def test_py_store_reads_ranges_and_writes(tmp_path, kind):
    store = _PyStore(tmp_path if kind == "path" else {})
    assert store.read("/a/b") is None

    store.write("/a/b", b"0123456789")

    assert store.read("a/b") == b"0123456789"
    assert store.read("/a/b", offset=2, length=3) == b"234"
    assert store.read("/a/b", suffix=4) == b"6789"
    assert store.read("/a/b", suffix=0) == b""


def test_js_zarr_store_mapping_face(tmp_path):
    (tmp_path / "zarr.json").write_text("{}")
    (tmp_path / "0").mkdir()
    (tmp_path / "0" / "zarr.json").write_text('{"a": 1}')
    store = JsZarrStore(tmp_path)

    assert json.loads(store["zarr.json"]) == {}
    assert "0/zarr.json" in store
    assert "1/zarr.json" not in store
    assert set(store) == {"zarr.json", "0/zarr.json"}
    assert store.node_path() == "/"

    view = store.with_prefix("0")

    assert json.loads(view["zarr.json"]) == {"a": 1}
    assert set(view) == {"zarr.json"}
    assert view.node_path("c/0") == "/0/c/0"
    with pytest.raises(KeyError):
        view["missing"]
    assert list(JsZarrStore("https://example.org/a.zarr")) == []  # cannot list

    store.close()  # no proxy yet: nothing to destroy
    store._handle["js"] = proxy = Mock()
    assert view.js is proxy
    view.close()

    proxy.destroy.assert_called_once_with()
    assert store._handle["js"] is None


def test_block_on_refuses_without_jspi():
    coroutine = asyncio.sleep(0)

    with pytest.raises(RuntimeError, match="runPythonAsync"):
        _block_on(coroutine)

    assert inspect.getcoroutinestate(coroutine) == inspect.CORO_CLOSED


def test_array_layout_reads_inner_chunks_and_attributes(tmp_path):
    attrs = {"k": [1, 2]}
    create_zarrista_array(tmp_path, "s", SHAPE, "uint8", CHUNKS, 3, chunks_per_shard=2)
    create_zarrista_array(tmp_path, "p", SHAPE, "uint8", CHUNKS, 3, attributes=attrs)
    create_zarrista_array(tmp_path, "v2", SHAPE, "uint8", CHUNKS, 2, attributes=attrs)
    store = JsZarrStore(tmp_path)

    assert _array_layout(store, "s") == (CHUNKS, SHAPE, {})
    assert _array_layout(store, "p") == (CHUNKS, CHUNKS, attrs)
    assert _array_layout(store, "v2") == (CHUNKS, CHUNKS, attrs)
    assert _array_layout(store.with_prefix("s"), None) == (CHUNKS, SHAPE, {})


def test_js_zarr_store_reads_http_urls_only():
    with pytest.raises(ValueError, match="HTTP"):
        JsZarrStore("s3://bucket/a.zarr")


@pytest.fixture
def use_js(monkeypatch):
    monkeypatch.setattr(_zarrista_utils, "_USE_JS", True)


def test_group_creation_needs_no_zarrista_on_pyodide(tmp_path, use_js, monkeypatch):
    monkeypatch.setitem(sys.modules, "zarrista", None)  # import would fail

    group = create_zarrista_subgroup(tmp_path, "a/b", {"k": 1}, 3)

    assert isinstance(group, LocalZarrGroup)
    assert group.attrs.asdict() == {"k": 1}
    assert (
        json.loads((tmp_path / "a" / "zarr.json").read_text())["node_type"] == "group"
    )


class _WriteTarget(JsArrayAdapter):
    """Records the shard-shaped writes the bridge would hand to zarrita."""

    def __init__(self):
        self.shape, self.ndim, self.dtype = SHAPE, 3, np.dtype("uint8")
        self.write_chunks, self.writes = (4, 3, 8), []

    def __setitem__(self, selection, value):
        self.writes.append((selection, value.shape))


def test_write_dask_array_writes_whole_shards_on_pyodide(use_js):
    target = _WriteTarget()
    write_dask_array(da.ones(SHAPE, dtype="uint8", chunks=CHUNKS), target)

    assert sorted(shape for _, shape in target.writes) == [(4, 3, 8), (4, 3, 8)]


class _Pool:
    """Stands in for pyodide_pool.WorkerPool: a submitted call has to pickle,
    as it would for a worker, then runs in this process."""

    pool_size = 2

    def __init__(self):
        self.calls = []

    async def submit(self, func, /, *args, **kwargs):
        func, args, kwargs = cloudpickle.loads(cloudpickle.dumps((func, args, kwargs)))
        self.calls.append(func)
        return func(*args, **kwargs)


def test_write_dask_array_computes_on_the_pool_on_pyodide(use_js, monkeypatch):
    monkeypatch.setattr(_js_zarr, "_block_on", asyncio.run)
    monkeypatch.setattr(_js_pool, "pool", _Pool)
    store_on_pool = Mock(wraps=_js_pool.store_on_pool)
    monkeypatch.setattr(_js_pool, "store_on_pool", store_on_pool)
    target = _WriteTarget()

    write_dask_array(da.ones(SHAPE, dtype="uint8", chunks=CHUNKS), target)

    assert store_on_pool.call_count == 1
    assert sorted(target.writes) == [
        ((slice(0, 4), slice(0, 3), slice(0, 8)), (4, 3, 8)),
        ((slice(0, 4), slice(3, 6), slice(0, 8)), (4, 3, 8)),
    ]


def test_pool_needs_the_switch_the_package_and_a_registered_pool(monkeypatch):
    fake = types.ModuleType("pyodide_pool")
    fake.default_pool = Mock(side_effect=RuntimeError("No JS worker pool"))
    monkeypatch.setitem(sys.modules, "pyodide_pool", fake)
    assert _js_pool.pool() is None

    fake.default_pool = Mock(return_value="the pool")
    assert _js_pool.pool() == "the pool"

    monkeypatch.setattr(config, "pyodide_pool", False)
    assert _js_pool.pool() is None

    monkeypatch.setattr(config, "pyodide_pool", "auto")
    monkeypatch.setitem(sys.modules, "pyodide_pool", None)  # not installed
    assert _js_pool.pool() is None


class _Unpicklable:
    """An array like JsArrayAdapter: reads give numpy, pickling fails."""

    def __init__(self, data):
        self._data = data
        self.shape, self.dtype, self.ndim = data.shape, data.dtype, data.ndim

    def __getitem__(self, selection):
        return self._data[selection]

    def __reduce__(self):
        raise TypeError("a JsProxy cannot be pickled")


@pytest.mark.parametrize(
    "method", [Methods.ITKWASM_GAUSSIAN, Methods.ITKWASM_BIN_SHRINK]
)
# A source already chunked like the level has no rechunk between its getter and
# the itkwasm task, the case where blockwise fusion could merge the two.
@pytest.mark.parametrize("source_chunks", [8, 16])
def test_store_on_pool_ships_one_block_per_itkwasm_task(
    method, source_chunks, monkeypatch
):
    monkeypatch.setattr(_js_zarr, "_block_on", asyncio.run)
    volume = np.arange(32**3, dtype=np.uint16).reshape(32, 32, 32) % 7
    source = da.from_array(_Unpicklable(volume), chunks=source_chunks)
    # _prep_for_write stacks a map_blocks on the itkwasm layer, as the chunked
    # write path does; blockwise fusion must not swallow the itkwasm tasks.
    level = _prep_for_write(
        to_multiscales(source, [2], method=method, chunks=8).images[1].data
    )
    pool = _Pool()
    target = np.zeros((20, 16, 16), dtype=level.dtype)
    region = (slice(2, 18), slice(0, 16), slice(0, 16))

    _js_pool.store_on_pool(pool, level, target, region)

    np.testing.assert_array_equal(target[region], level.compute())
    target[region] = 0
    assert not target.any()
    # One task per 8**3 input block; the store reads, slicing and halo
    # assembly ran on the driver, so the array-like never had to pickle.
    assert len(pool.calls) == (32 // 8) ** 3
    assert {task.func.__module__ for task in pool.calls} == {
        "ngff_zarr.methods._itkwasm"
    }


def test_store_on_pool_cancels_the_rest_when_a_task_fails(monkeypatch):
    # An owned loop: asyncio.run would cancel leftover tasks itself on exit.
    loop = asyncio.new_event_loop()
    monkeypatch.setattr(_js_zarr, "_block_on", loop.run_until_complete)
    cancelled = []

    class FailingPool:
        pool_size = 2
        submitted = 0

        async def submit(self, func, /, *args, **kwargs):
            self.submitted += 1
            if self.submitted == 1:
                raise RuntimeError("worker died")
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.append(func)
                raise

    source = da.ones((16, 16, 16), dtype="uint8", chunks=8)
    level = (
        to_multiscales(source, [2], method=Methods.ITKWASM_BIN_SHRINK, chunks=4)
        .images[1]
        .data
    )
    pool = FailingPool()

    with pytest.raises(RuntimeError, match="worker died"):
        _js_pool.store_on_pool(pool, level, np.zeros((8, 8, 8), dtype="uint8"))
    loop.run_until_complete(asyncio.sleep(0))  # deliver the cancellations
    loop.close()

    # The failure surfaced with the other in-flight blocks pending; none leaked,
    # and the driver never ran ahead of the workers.
    assert pool.submitted == 2 * pool.pool_size
    assert len(cancelled) == pool.submitted - 1


class _DriverHandle(JsArrayAdapter):
    """An array as the driver holds it. With a *token* it is URL-backed: the
    workers read it and a read made here fails. Without one it is local."""

    def __init__(self, data, token=None):
        self._data = data
        self.shape, self.dtype, self.ndim = data.shape, data.dtype, data.ndim
        if token is not None:
            self.remote = ("https://example.org/a.zarr", "/0", token)

    def _fetch(self, normalized):
        if self.remote is not None:
            raise AssertionError("a URL-backed array was read on the driver")
        return self._data[normalized]


@pytest.mark.parametrize(
    "selection",
    [
        (slice(0, 0), slice(0, 0), slice(0, 0)),
        slice(0, 0),
        (slice(None), slice(4, 2)),
        (slice(0, 0), 3),
        (1, slice(None), slice(8, 8)),
        (slice(None), slice(5, 1, 2)),
        (Ellipsis, slice(0, 0)),
    ],
    ids=str,
)
def test_an_empty_selection_never_reaches_javascript(selection, monkeypatch):
    # zarrita rejects an empty selection, and Pyodide reports the rejected
    # promise through sys.excepthook although the OSError is handled.
    javascript = Mock(side_effect=AssertionError("an empty read went to JavaScript"))
    monkeypatch.setattr(_js_zarr, "_js", javascript)
    monkeypatch.setattr(_js_zarr, "_block_on", javascript)
    array = JsArrayAdapter(SimpleNamespace(shape=SHAPE, dtype="uint16"), CHUNKS, SHAPE)

    empty = array[selection]

    expected = np.zeros(SHAPE, dtype="uint16")[selection]
    assert expected.size == 0
    assert isinstance(empty, np.ndarray)
    assert (empty.shape, empty.dtype) == (expected.shape, expected.dtype)


@pytest.mark.parametrize("selection", [4, (0, 6), (slice(None), 99), -5, -100], ids=str)
def test_an_integer_out_of_range_raises_index_error(selection, monkeypatch):
    # Clamped, its length-1 slice would be an empty read or write, or a large
    # negative index would wrap onto a valid plane; numpy raises IndexError.
    javascript = Mock(side_effect=AssertionError("the index went to JavaScript"))
    monkeypatch.setattr(_js_zarr, "_js", javascript)
    monkeypatch.setattr(_js_zarr, "_block_on", javascript)
    array = JsArrayAdapter(SimpleNamespace(shape=SHAPE, dtype="uint16"), CHUNKS, SHAPE)

    with pytest.raises(IndexError, match="out of bounds"):
        np.zeros(SHAPE)[selection]
    with pytest.raises(IndexError, match="out of bounds"):
        array[selection]
    with pytest.raises(IndexError, match="out of bounds"):
        array[selection] = 0


@pytest.mark.parametrize(
    "selection",
    [
        (slice(0, 1), slice(0, 1), slice(0, 1)),
        (1, slice(None)),
        (-SHAPE[0], slice(None)),
        slice(None),
    ],
    ids=str,
)
def test_a_selection_with_elements_still_reads_from_javascript(selection, monkeypatch):
    # The guard against empty reads must not swallow a read of one element.
    volume = np.arange(np.prod(SHAPE), dtype="uint16").reshape(SHAPE)
    # zarr.slice is the builtin, so the fake zarrGet hands back the slices it
    # was asked for and the fake _from_chunk the part of volume they select.
    zarr_get = Mock(side_effect=lambda _arr, slices: tuple(slices))
    js = SimpleNamespace(zarr=SimpleNamespace(slice=slice), zarrGet=zarr_get)
    monkeypatch.setattr(_js_zarr, "_js", lambda: js)
    monkeypatch.setattr(_js_zarr, "_block_on", lambda value: value)
    monkeypatch.setattr(_js_zarr, "_to_js", lambda value: value)
    from_chunk = Mock(side_effect=lambda slices, _dtype: volume[slices])
    monkeypatch.setattr(_js_zarr, "_from_chunk", from_chunk)
    array = JsArrayAdapter(SimpleNamespace(shape=SHAPE, dtype="uint16"), CHUNKS, SHAPE)

    result = array[selection]

    assert zarr_get.call_count == 1
    assert from_chunk.call_args.args[1] == np.dtype("uint16")
    np.testing.assert_array_equal(result, volume[selection])


def test_wrapping_a_js_array_for_dask_reads_nothing(monkeypatch):
    # dask asks an array it wraps for a zero-size block and falls back when
    # that raises, so the calls are counted: an exception would go unseen.
    javascript = Mock(side_effect=AssertionError("to_dask read from JavaScript"))
    monkeypatch.setattr(_js_zarr, "_js", javascript)
    monkeypatch.setattr(_js_zarr, "_block_on", javascript)
    array = JsArrayAdapter(SimpleNamespace(shape=SHAPE, dtype="uint16"), CHUNKS, SHAPE)

    lazy = array.to_dask()

    assert javascript.call_count == 0
    assert (lazy.shape, lazy.dtype, lazy.chunksize) == (SHAPE, np.uint16, CHUNKS)
    assert isinstance(lazy._meta, np.ndarray)


def test_open_js_array_records_where_a_url_backed_array_lives(tmp_path, monkeypatch):
    zarr = SimpleNamespace(
        root=lambda _store: SimpleNamespace(resolve=lambda path: path),
        open=lambda _location, _options: SimpleNamespace(shape=SHAPE, dtype="uint8"),
    )
    monkeypatch.setattr(_js_zarr, "_js", lambda: SimpleNamespace(zarr=zarr))
    monkeypatch.setattr(_js_zarr, "_block_on", lambda value: value)
    monkeypatch.setattr(_js_zarr, "_to_js", lambda value: value)
    layout = (CHUNKS, CHUNKS, {})
    monkeypatch.setattr(_js_zarr, "_array_layout", lambda _store, _component: layout)
    monkeypatch.setattr(JsZarrStore, "js", "the zarrita store")

    well = JsZarrStore("https://h/plate.zarr").with_prefix("A/1")
    first, again = _js_zarr.open_js_array(well, "0"), _js_zarr.open_js_array(well, "0")

    # The URL and the path from the store root, prefix included, are what a
    # worker opens; the token tells one open from the next.
    assert first.remote[:2] == again.remote[:2] == ("https://h/plate.zarr", "/A/1/0")
    assert first.remote[2] != again.remote[2]
    assert _js_zarr.open_js_array(JsZarrStore(tmp_path), "0").remote is None


def test_a_url_backed_array_pickles_as_a_reopen_by_url(monkeypatch):
    _js_zarr._reopen.cache_clear()
    opens = Mock(return_value="the worker's handle")
    monkeypatch.setattr(_js_zarr, "open_js_array", opens)
    monkeypatch.setattr(config, "js_package_url", "https://example.org/ngff-zarr.js")
    array = _DriverHandle(np.zeros(SHAPE, dtype="uint8"), "pickles")
    payload = cloudpickle.dumps(array)
    monkeypatch.setattr(config, "js_package_url", "a worker's own default")

    # Every task reading the array carries it; a worker opens it once.
    assert cloudpickle.loads(payload) == "the worker's handle"
    assert cloudpickle.loads(payload) == "the worker's handle"

    assert opens.call_count == 1
    store, node_path = opens.call_args.args
    assert (store.source, node_path) == ("https://example.org/a.zarr", "/0")
    assert config.js_package_url == "https://example.org/ngff-zarr.js"

    array.remote = None  # as for a store only the driver can reach
    with pytest.raises(TypeError, match="URL-backed"):
        cloudpickle.dumps(array)


@pytest.mark.parametrize("token", ["reads on the workers", None], ids=["url", "local"])
def test_store_on_pool_reads_only_a_url_backed_source_on_the_workers(
    token, monkeypatch
):
    _js_zarr._reopen.cache_clear()
    monkeypatch.setattr(_js_zarr, "_block_on", asyncio.run)
    volume = np.arange(32**3, dtype=np.uint16).reshape(32, 32, 32) % 7
    opens = Mock(return_value=_Unpicklable(volume))  # what a worker re-opens
    monkeypatch.setattr(_js_zarr, "open_js_array", opens)

    def level_of(array):
        source = da.from_array(array, chunks=8)
        method = Methods.ITKWASM_BIN_SHRINK
        return to_multiscales(source, [2], method=method, chunks=8).images[1].data

    level = level_of(_DriverHandle(volume, token))
    assert opens.call_count == 0  # building the graph opens nothing again
    pool = _Pool()
    target = np.zeros(level.shape, dtype=level.dtype)

    _js_pool.store_on_pool(pool, level, target)

    np.testing.assert_array_equal(target, level_of(volume).compute())
    reads = [task for task in pool.calls if task.func is getter]
    blocks = (32 // 8) ** 3
    assert len(pool.calls) - len(reads) == blocks  # the itkwasm tasks
    # URL-backed: each chunk's getter travelled too and read the array the
    # workers opened, once; the driver's handle was never read. Local: the
    # array cannot pickle, so every read stayed on the driver.
    assert len(reads) == (blocks if token else 0)
    assert opens.call_count == (1 if token else 0)


class _Opened(JsArrayAdapter):
    """What the stubbed bridge hands back: enough for the seams' return paths."""

    def __init__(self):
        self.shape, self.ndim, self.dtype = SHAPE, 3, np.dtype("uint8")
        self.chunks = self.write_chunks = CHUNKS

    def to_dask(self):
        return "lazy"


@pytest.fixture
def js_opens(use_js, monkeypatch):
    """Record every array open the seams route to the bridge."""
    opened = []

    def open_js_array(store, component=None, store_path=None, node_path=None):
        opened.append((store.source, store.prefix, component, store_path, node_path))
        if component == "missing":
            raise KeyError(component)
        return _Opened()

    monkeypatch.setattr(_js_zarr, "open_js_array", open_js_array)
    return opened


def test_create_array_passes_every_argument_to_the_bridge_on_pyodide(
    tmp_path, use_js, monkeypatch
):
    calls = []
    signature = inspect.signature(_js_zarr.create_js_array)
    monkeypatch.setattr(_js_zarr, "create_js_array", lambda *a: calls.append(a))
    kwargs = {
        "compressor": {"id": "gzip"},
        "chunks_per_shard": 2,
        "dimension_names": ("z", "y", "x"),
        "fill_value": 1,
        "attributes": {"k": 1},
        "chunk_key_encoding": {"name": "v2", "configuration": {"separator": "."}},
    }

    create_zarrista_array(tmp_path, "a", SHAPE, "uint8", CHUNKS, 3, **kwargs)

    bound = signature.bind(*calls[0]).arguments
    assert bound == {
        "path": tmp_path,
        "name": "a",
        "shape": SHAPE,
        "dtype": "uint8",
        "chunks": CHUNKS,
        "zarr_format": 3,
        "dimension_separator": "/",
        "compressors": None,
        "shards": None,
        **kwargs,
    }


def test_local_opens_route_through_the_bridge_on_pyodide(tmp_path, js_opens):
    adapter = open_zarrista_array(tmp_path, "0")
    assert isinstance(adapter, _Opened)
    assert open_zarrista_lazy(tmp_path, "0") == "lazy"
    assert open_lazy_array(JsZarrStore(tmp_path).with_prefix("w"), "0") == "lazy"
    # Creation writes the doc then opens it; a local handle opens it again
    # and reads its chunk grid from the adapter.
    create_zarrista_array(tmp_path, "a", SHAPE, "uint8", CHUNKS, 3)
    node = open_local_node(tmp_path, "a", zarr_format=3)
    assert node.chunks == CHUNKS
    assert node.to_dask() == "lazy"
    # .ozx archives go through the bridge over the zip mapping.
    archive = tmp_path / "img.ozx"
    zipfile.ZipFile(archive, "w").close()
    assert open_lazy_array(ZipReadStore(archive), "0") == "lazy"

    sources = [
        (src if isinstance(src, Path) else type(src), p, c)
        for src, p, c, *_ in js_opens
    ]
    assert sources == [
        (tmp_path, "", "0"),
        (tmp_path, "", "0"),
        (tmp_path, "w", "0"),
        (tmp_path, "", "a"),  # create
        (tmp_path, "", "a"),  # .chunks
        (tmp_path, "", "a"),  # .to_dask()
        (ZipReadStore, "", "0"),
    ]
    assert js_opens[0][3:] == (tmp_path, "0")  # store_path/node_path for the writer


def test_open_array_on_a_url_returns_the_adapter_on_pyodide(js_opens):
    assert isinstance(open_array("https://h/a.zarr", "0"), _Opened)
    assert js_opens == [("https://h/a.zarr", "", "0", None, None)]
    with pytest.warns(UserWarning, match="storage_options are ignored"):
        open_array("https://h/a.zarr", "0", storage_options={"headers": {}})
    with pytest.raises(FileNotFoundError, match="missing"):
        open_array("https://h/a.zarr", "missing")


def test_from_ome_zarr_routes_urls_to_the_js_store_on_pyodide(use_js, monkeypatch):
    from ngff_zarr import from_ome_zarr

    # The package re-exports the function under the module's name.
    reader = importlib.import_module("ngff_zarr.from_ngff_zarr")
    monkeypatch.setattr(reader, "_USE_JS", True)
    asked = []

    def getitem(self, key):
        asked.append((self.source, key))
        raise KeyError(key)

    monkeypatch.setattr(JsZarrStore, "__getitem__", getitem)

    with pytest.raises(ValueError, match="group"):
        from_ome_zarr("https://example.org/a.zarr")

    assert ("https://example.org/a.zarr", "zarr.json") in asked


def test_hcs_plates_read_urls_through_the_js_store_on_pyodide(use_js, monkeypatch):
    monkeypatch.setattr(hcs, "_USE_JS", True)
    asked = []

    def getitem(self, key):
        asked.append((self.source, key))
        raise KeyError(key)

    monkeypatch.setattr(JsZarrStore, "__getitem__", getitem)

    with pytest.raises(ValueError, match="group"):
        hcs.from_hcs_zarr("https://example.org/plate.zarr")

    assert ("https://example.org/plate.zarr", "zarr.json") in asked


def test_hcs_wells_open_fields_as_prefixed_js_store_views(monkeypatch):
    opened = []
    monkeypatch.setattr(
        hcs,
        "from_ome_zarr",
        lambda store, **_: opened.append(store) or store,
    )
    well = hcs.HCSWell(
        JsZarrStore("https://example.org/plate.zarr"),
        "A/1",
        PlateWell(path="A/1", rowIndex=0, columnIndex=0),
        Well(images=[WellImage(path="0")]),
    )

    assert well.get_image(0) is opened[0]

    assert (opened[0].source, opened[0].prefix) == (
        "https://example.org/plate.zarr",
        "A/1/0",
    )


def test_every_zarr_v3_dtype_has_a_typed_array():
    for name in ("bool", "int8", "uint16", "int64", "float16", "float64"):
        assert _numpy_to_zarr_dtype(np.dtype(name)) in TYPED_ARRAYS
    assert TYPED_ARRAYS["int64"] == "BigInt64Array"
    assert TYPED_ARRAYS["bool"] == "Uint8Array"


@pytest.mark.parametrize(
    ("method", "twins"),
    [
        (Methods.ITKWASM_GAUSSIAN, {"gaussian_kernel_radius", "downsample"}),
        (Methods.ITKWASM_BIN_SHRINK, {"downsample_bin_shrink"}),
        (
            Methods.ITKWASM_LABEL_IMAGE,
            {"gaussian_kernel_radius", "downsample_label_image"},
        ),
    ],
)
def test_itkwasm_downsampling_awaits_the_async_twins_on_pyodide(
    method, twins, monkeypatch
):
    import itkwasm_downsample

    volume = np.arange(16**3, dtype=np.uint16).reshape(16, 16, 16) % 7
    native = [
        image.data.compute()
        for image in to_multiscales(volume, [2], method=method, chunks=8).images
    ]
    awaited = set()

    def twin(name):
        async def call(*args, **kwargs):
            awaited.add(name)
            return getattr(itkwasm_downsample, name)(*args, **kwargs)

        return call

    for name in twins:
        monkeypatch.setattr(itkwasm_downsample, f"{name}_async", twin(name))
    monkeypatch.setattr(_itkwasm_pipelines, "_USE_JS", True)
    monkeypatch.setattr(_js_zarr, "_block_on", asyncio.run)

    images = to_multiscales(volume, [2], method=method, chunks=8).images

    for image, expected in zip(images, native):
        np.testing.assert_array_equal(image.data.compute(), expected)
    assert awaited == twins


#: sha256 prefixes of the uint16 pyramid below, computed with the WASI build of
#: itkwasm-downsample 2.0.2; test/pyodide/test_pyodide.py checks the same
#: values against the Emscripten build.
PYRAMID_DIGESTS = ["257df0ff4ff55204", "7bd266d79dec4343", "fd60f9720d24832c"]


def test_itkwasm_pyramid_matches_the_pyodide_reference():
    volume = np.random.default_rng(0).integers(0, 4096, (64, 64, 64), dtype=np.uint16)

    images = to_multiscales(volume, scale_factors=[2, 4], chunks=32).images

    digests = [
        hashlib.sha256(i.data.compute().tobytes()).hexdigest()[:16] for i in images
    ]
    assert digests == PYRAMID_DIGESTS
