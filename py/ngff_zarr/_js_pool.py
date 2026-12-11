# SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC
# SPDX-License-Identifier: MIT
"""Pyodide only: compute the heavy tasks of a dask graph on a pyodide-pool.

A dask array graph is mostly plumbing: slicing, halo concatenation, casts.
Shipping all of it to pool workers would move every block several times, so
only two kinds of task travel: the ngff-zarr block functions that run an
itkwasm pipeline, and the chunk reads of a URL-backed array, which a worker
opens again from its URL (``JsArrayAdapter.__reduce__``). The driver evaluates
the rest, reads the stores only it can reach (the Emscripten filesystem, a
mapping) and writes the finished blocks itself.
"""

import asyncio

from dask._task_spec import Task, convert_legacy_graph
from dask.array.core import slices_from_chunks
from dask.core import flatten

from ._js_zarr import JsArrayAdapter
from .config import config

#: Tasks calling into this module run on the pool, as do URL-backed reads;
#: everything else is cheap.
_POOL_TASK_MODULE = "ngff_zarr.methods._itkwasm"


def pool():
    """The registered ``pyodide_pool`` pool, or ``None`` to compute serially."""
    if not config.pyodide_pool:
        return None
    try:
        import pyodide_pool

        return pyodide_pool.default_pool()
    except (ImportError, RuntimeError):  # not installed, or no JS pool registered
        return None


def _is_pool_task(node, values) -> bool:
    """Whether *node*, given its input *values*, runs on a worker."""
    if not isinstance(node, Task):
        return False
    return getattr(node.func, "__module__", None) == _POOL_TASK_MODULE or any(
        isinstance(value, JsArrayAdapter) and value.remote is not None
        for value in values.values()
    )


async def _compute(pool, dsk, keys, consume):
    """Evaluate *dsk*; call ``consume(key, value)`` for each of *keys*.

    Pool tasks run concurrently on the workers, at most two in flight per
    worker, so input is read only as fast as the workers consume it; the driver
    runs the rest as soon as their inputs exist and drops every intermediate
    value once its last dependent has consumed it.
    """
    dependents = {key: set() for key in dsk}
    for key, node in dsk.items():
        for dep in node.dependencies:
            dependents[dep].add(key)
    waiting = {key: len(node.dependencies) for key, node in dsk.items()}
    uses = {key: len(deps) for key, deps in dependents.items()}
    requested = set(keys)
    cache, pending = {}, {}
    ready = [key for key, count in waiting.items() if count == 0]

    def finish(key, value):
        if key in requested:
            consume(key, value)
        if uses[key]:
            cache[key] = value
        for dep in dsk[key].dependencies:
            uses[dep] -= 1
            if uses[dep] == 0:
                cache.pop(dep, None)
        for dependent in dependents[key]:
            waiting[dependent] -= 1
            if waiting[dependent] == 0:
                ready.append(dependent)

    try:
        while ready or pending:
            while ready and len(pending) < 2 * pool.pool_size:
                key = ready.pop()
                node = dsk[key]
                values = {dep: cache[dep] for dep in node.dependencies}
                if _is_pool_task(node, values):
                    pending[key] = asyncio.ensure_future(pool.submit(node, values))
                else:
                    finish(key, node(values))
            if pending:
                done, _ = await asyncio.wait(
                    pending.values(), return_when=asyncio.FIRST_COMPLETED
                )
                for key in [k for k, future in pending.items() if future in done]:
                    finish(key, pending.pop(key).result())
    except BaseException:
        for future in pending.values():
            future.cancel()
        raise


def store_on_pool(pool, darr, target, region=None) -> None:
    """Write dask array *darr* into *target* (at *region*), computing on *pool*."""
    from ._js_zarr import _block_on

    # The unoptimized graph: dask's blockwise fusion would merge an itkwasm call
    # with the store read feeding it (a source already chunked like the level)
    # or with the halo slices of its neighbours into one task that the pool
    # never sees; unfused, each pool task takes exactly one finished block.
    keys = list(flatten(darr.__dask_keys__()))
    dsk = convert_legacy_graph(dict(darr.__dask_graph__().cull(keys)))
    region = tuple(region) if region is not None else ()
    region += (slice(None),) * (darr.ndim - len(region))
    offsets = [s.start or 0 for s in region]
    slices = dict(zip(keys, slices_from_chunks(darr.chunks)))

    def consume(key, block):
        target[
            tuple(
                # The step survives so a stepped region fails in the adapter,
                # which rejects steps, instead of landing contiguously.
                slice(s.start + offset, s.stop + offset, r.step)
                for s, offset, r in zip(slices[key], offsets, region)
            )
        ] = block

    _block_on(_compute(pool, dsk, keys, consume))
