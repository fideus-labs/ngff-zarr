<!-- SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC -->
<!-- SPDX-License-Identifier: MIT -->
# 🌐 Pyodide

`ngff-zarr` runs inside [Pyodide], Python compiled to WebAssembly, in browsers
and in Node. The public API is the same as on a native install: `from_ome_zarr`,
`to_multiscales`, `to_ome_zarr`, `from_hcs_zarr`, `open_array` and the rest.
Underneath, chunk encoding, decoding and sharding run in the
[`@fideus-labs/ngff-zarr`](./typescript.md) JavaScript package, because the
Rust-backed [zarrista] engine has no Pyodide build.

```python
import micropip

await micropip.install("ngff-zarr")

from ngff_zarr import from_ome_zarr, to_multiscales, to_ome_zarr

image = from_ome_zarr("https://example.org/image.ome.zarr").images[0]
multiscales = to_multiscales(image, scale_factors=[2, 4])
to_ome_zarr("/tmp/image.ome.zarr", multiscales)
```

micropip installs every dependency, including the Emscripten build of
`itkwasm-downsample` that the default downsampling method uses.

To see it at work, open a lesson of the [tutorial](./tutorial/index.md) with
its **Run this lesson in your browser** button. The lesson becomes a notebook
in JupyterLite's Pyodide kernel and reads, downsamples and writes OME-Zarr in
your browser tab.

## Requirements

Python waits for JavaScript promises with JSPI (JavaScript Promise
Integration, `pyodide.ffi.run_sync`). Two things have to hold:

- **A JSPI-capable runtime:** Chrome and Edge 137+, Firefox 153+, Safari 27+,
  Node 25+. Node 24 needs `--experimental-wasm-jspi`.
- **A promising entry point:** the code must be entered through
  `pyodide.runPythonAsync`, an `async` Python function, or
  `PyProxy.callPromising()`. The [Pyodide REPL] and [JupyterLite]'s Pyodide
  kernel run every cell this way, so nothing is needed there. A plain
  `pyodide.runPython` call raises a `RuntimeError` naming these entry points.

## What works

- Reading OME-Zarr 0.4, 0.5 and 0.6 (zarr v2 and v3, sharded or not) from
  URLs, from the Emscripten filesystem, and from `.ozx` archives.
- Writing OME-Zarr 0.4, 0.5 and 0.6 to the Emscripten filesystem as a
  directory. From 0.5 on, which is stored in Zarr v3, the arrays can also be
  sharded and the store can be an `.ozx` archive. A `metadata_only=True` store,
  filled later through `open_array`, has to be a directory: an `.ozx` archive is
  written in one piece.
- `to_multiscales` with the `ITKWASM_GAUSSIAN`, `ITKWASM_BIN_SHRINK` and
  `ITKWASM_LABEL_IMAGE` methods. dask computes on its synchronous scheduler,
  or on a worker pool when the host registers one (see
  [Parallel downsampling](#parallel-downsampling)).
- HCS plates, read by path or URL, and written with `to_hcs_zarr` and
  `write_hcs_well_image`.
- Integer, floating point and `bool` data types; the test harness round-trips
  `uint8`, `uint16`, `int16`, `int32`, `int64`, `float32`, `float64` and
  `bool` in both OME-Zarr versions.

## What does not

- The command line interface.
- Remote writes. Write to the Emscripten filesystem and upload afterwards, as
  on other platforms.
- `storage_options` on reads. URLs are fetched as they are, so the server has
  to allow the request (CORS in browsers); passing options emits a warning.
- Remote `.ozx` archives. Download the archive and read the local file;
  the read raises `NotImplementedError` otherwise.
- Writing sharded `bool` arrays; unsharded ones work.
- Writing with the gzip codec, for Zarr v2 and v3 alike: the JavaScript codec
  workers decode gzip and do not encode it, so the write raises an `OSError`,
  `zarrSet worker-accelerated write failed`. The codec is named in the `cause`
  of the JavaScript error beneath it: `Failed to encode chunk via codec "gzip"`.
  Reading a gzip-compressed store works. Write with zstd, the default, or with
  blosc.
- Listing the children of a URL store. Readers that navigate by the paths in
  the OME metadata, multiscales and HCS included, are unaffected.
- The `ITK_*` downsampling methods: native ITK has no Pyodide build.

`.ozx` archives are read through whole-member decompression per request, so a
large sharded archive reads slower than the same store as a directory.

## Where the JavaScript comes from

The first zarr operation imports the JavaScript package once, from one of two
places:

1. A module the host registered as `ngff_zarr_js`. Applications that bundle
   their own JavaScript, and Node (which cannot `import()` an `https://` URL),
   use this route:

   ```js
   import * as ngffZarr from "@fideus-labs/ngff-zarr";
   import * as zarr from "zarrita";

   pyodide.registerJsModule("ngff_zarr_js", { ...ngffZarr, zarr });
   ```

   `zarr` is the [zarrita] instance the package itself depends on; register
   the same one so arrays opened by one are understood by the other.
   `py/test/pyodide/run.mjs` in the repository is a complete Node example;
   the module it registers, `ngff-zarr-node.mjs` beside it, carries the codec
   worker setting Node needs.

2. Otherwise, `ngff_zarr.config.js_package_url`, which defaults to the
   package's browser entry on esm.sh, pinned to the release the Python package
   was tested with. Point it at a copy you host before the first zarr call:

   ```python
   from ngff_zarr import config

   config.js_package_url = "https://static.example.org/ngff-zarr/browser.js"
   ```

## Parallel downsampling

A Pyodide interpreter has one thread. With a [pyodide-pool] worker pool, one
Pyodide interpreter per Web Worker (or Node worker thread), `to_ome_zarr` runs
the itkwasm downsampling of each block, and the chunk reads of an input given
by URL, on the workers while the driver keeps assembling the blocks and writing
the store. The
`pyodide-pool` wheel, installed with `ngff-zarr` on Pyodide, ships the
JavaScript pool, so a notebook or a page creates one from Python:

```python
import pyodide_pool

pool = await pyodide_pool.create_pool(4)
```

The workers spawn as nested Web Workers from a `blob:` URL and the bundle is
imported from a `data:` URL, so a page with a content security policy has to
allow both. A JavaScript host can instead create the pool itself, from the
bundle in the installed wheel, and register it as `js_pyodide_pool`. Node has
to, because its worker threads cannot run blob workers or import Pyodide from
a CDN; `py/test/pyodide/run.mjs` shows that setup, including the itkwasm shim
and the `ngff_zarr_js` module each worker needs there:

```js
const bundle = pyodide.runPython(
  `from importlib.resources import files; str(files("pyodide_pool") / "pyodide-pool.browser.js")`,
);
const dataUrl = (source) =>
  `data:text/javascript;base64,${Buffer.from(source).toString("base64")}`;
const { PyodidePool, workerBlobUrl } = await import(
  dataUrl(pyodide.FS.readFile(bundle))
);
// The bundle's worker and the host's own Pyodide, in forms Node can load
const worker = await (await fetch(workerBlobUrl())).text();
const pool = new PyodidePool({
  poolSize: 4,
  workerUrl: new URL(dataUrl(worker)),
  pyodideSource: { moduleURL: import.meta.resolve("pyodide") },
});
pyodide.registerJsModule("js_pyodide_pool", { pool });
```

Nothing changes on the ngff-zarr side: with a pool registered, a write sends
its itkwasm downsampling tasks and the chunk reads of a URL input to the pool
and evaluates the rest of its graph, the slicing, halo assembly and casts, on
the driver. `ngff_zarr.config.pyodide_pool = False` keeps everything on the
driver. Workers
install the driver's packages on their first task, so the whole
run needs network access to PyPI, or a wheel URL the workers can fetch. Pool
workers need the same JSPI-capable runtime as the driver.

An input read from a URL is read on the workers: each one opens the array
again from its URL, then fetches and decodes the chunks its tasks ask for, so
the driver fetches only the metadata it needed to open the store. A worker
gets the JavaScript package the way the driver does (see
[Where the JavaScript comes from](#where-the-javascript-comes-from)): from the
driver's `ngff_zarr.config.js_package_url`, unless a module is registered as
`ngff_zarr_js` in that worker. A module registered on the driver does not
reach the workers, and Node, which cannot import the package from a URL, has
to register one in every worker; without it a write from a URL input fails
there. A worker also fetches with its own `fetch`, so a wrapper a page put
around its own, to add credentials for instance, does not apply; set
`ngff_zarr.config.pyodide_pool = False` for such a store.

An input on the Emscripten filesystem or in a mapping exists only on the
driver and is read there. So is each level just written, from which the write
downsamples the next one that `to_multiscales` generated. Levels written as
given, such as those of a pyramid read from a URL and copied, are read from
their URL on the workers.

Each block crosses to a worker and back, so a pool is not faster for every
write. One worker is slower than the driver alone, and a write with a single
block to compute gains nothing from any number of them. Beyond that the gain
depends on the workload. Downsampling gains from the blocks computed at once.
Reads of a URL input gain when the server takes tens of milliseconds or more
to answer, as a remote one does, because the workers wait on several requests
at once; a server that answers at once, on the same machine for instance, is
read faster by the driver, and `ngff_zarr.config.pyodide_pool = False` leaves
the whole write to it.

## Downsampling in a browser

The itkwasm pipelines run through the `itkwasm-downsample-emscripten` wheel,
which executes each pipeline in a web worker. This works in Chromium in
JupyterLite's Pyodide kernel: the [tutorial](./tutorial/index.md)'s lessons
downsample there with `ITKWASM_GAUSSIAN`, `ITKWASM_BIN_SHRINK` and
`ITKWASM_LABEL_IMAGE`, and `scripts/docs/check_tutorial.mjs` in the repository
runs every lesson in headless Chromium. The Node harness swaps in the
package's Node build instead.

The first pipeline call emits one `RuntimeWarning`,
`JsProxy.as_object_map() is deprecated`. It comes from the wheel and the
result is unaffected. The lessons silence it with
`warnings.filterwarnings("ignore", message="JsProxy.as_object_map")`.

Should a page raise a `Worker` error on the first `to_multiscales` call, for
instance under a content security policy that forbids the worker,
`itkwasm.pyodide` offers two switches: set
`itkwasm.pyodide.js_resources.web_worker = False` to run the pipelines on the
main thread, or give the wrapper an explicit worker URL with
`itkwasm_downsample_emscripten.js_package.js_package.config = JsPackageConfig(module_url, pipeline_worker_url=...)`.

[Pyodide]: https://pyodide.org
[pyodide-pool]: https://github.com/fideus-labs/python-wasm-parallelism
[Pyodide REPL]: https://pyodide.org/en/stable/console.html
[JupyterLite]: https://jupyterlite.readthedocs.io/en/latest/try/lab
[zarrista]: https://github.com/developmentseed/zarrista
