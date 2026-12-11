// What Python imports as `ngff_zarr_js` under Node, on the driver and in every
// pyodide-pool worker: each interpreter registers its own copy, because Node
// cannot import() the package from a CDN the way a browser worker does.
import * as ngffZarr from "@fideus-labs/ngff-zarr";

export * as zarr from "zarrita";

// The npm build inlines its codec worker as a blob: URL, which Node's
// worker_threads refuse; an undefined workerUrl makes fizarrita pick its
// packaged node worker entry instead.
const nodeWorker = { workerUrl: undefined };
export const zarrGet = (arr, sel, opts) =>
  ngffZarr.zarrGet(arr, sel, { ...nodeWorker, ...opts });
export const zarrSet = (arr, sel, value, opts) =>
  ngffZarr.zarrSet(arr, sel, value, { ...nodeWorker, ...opts });
