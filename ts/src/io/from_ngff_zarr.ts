// SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC
// SPDX-License-Identifier: MIT
import * as zarr from "zarrita";

import { NgffMultiscales } from "../types/multiscales.ts";
import type { NgffScene } from "../types/scene.ts";
import { childStore, hasSceneMetadata, readScene } from "./scene_common.ts";
import { checkPathBelowRoot } from "../utils/store_below.ts";
import {
  hasTransformationMetadata,
  readTransformation,
} from "./transformation_common.ts";
import type { V06Transform } from "../types/zarr_metadata.ts";
import { isV06Version, NgffVersion } from "../types/supported_versions.ts";
import {
  fromZarrAttrsV04,
  fromZarrAttrsV05,
  fromZarrAttrsV06,
} from "../utils/from_zarr_attrs.ts";
import {
  detectVersion,
  extractMethodMetadata,
} from "../utils/parse_metadata.ts";
import { zarrGet } from "../utils/worker_pool.ts";
import { ensureRangeReads } from "../utils/sharding.ts";
import { isOzxPath } from "./rfc9_zip.ts";
import {
  createHfStore,
  HfHubError,
  type HfStoreOptions,
  isHfLocation,
} from "./hf_store.ts";
import { storeProblems, ValidationError } from "../utils/validate.ts";

export type { ChunkCache } from "../utils/worker_pool.ts";

export interface FromOmeZarrOptions {
  /**
   * What the store holds, like zarrita's `open`: a multiscales image (the
   * default), a scene ({@link NgffScene}, with the images it references), or
   * a transformation on its own ({@link V06Transform}). A store that holds
   * another kind throws.
   */
  kind?: "multiscales" | "scene" | "transformation";
  /** Enable schema validation of OME-Zarr metadata. */
  validate?: boolean;
  /** Expected OME-Zarr version. */
  version?: "0.4" | "0.5" | "0.6" | "0.9.dev1";
  /**
   * Optional decoded-chunk cache passed to `zarrGet` calls.
   *
   * Any object with `get(key)` and `set(key, value)` works — a plain `Map`
   * is the simplest option. For bounded memory use an LRU cache.
   *
   * @see {@link https://github.com/fideus-labs/worker-pool/tree/main/fizarrita#chunk-caching}
   */
  cache?: import("../utils/worker_pool.ts").ChunkCache;
  /**
   * Read below this path of the store rather than at its root, as if the
   * group there were the root of a store of its own: a displacement field a
   * transformation references by `path`, or one image of a scene. A path or
   * a URL is joined with it; a store object, such as a MemoryStore or a
   * zipped `.ozx` store, is read below it.
   */
  path?: string;
  /**
   * How a store on the Hugging Face Hub is read, for an `hf://` URI or a URL
   * of the Hub: a `token` for a private or gated repository, the `revision`,
   * and so on. See {@link HfStoreOptions}.
   */
  hf?: HfStoreOptions;
}

/** @deprecated Use {@link FromOmeZarrOptions} instead. */
export type FromNgffZarrOptions = FromOmeZarrOptions;

export type MemoryStore = Map<string, Uint8Array>;

export function fromOmeZarr(
  store: string | MemoryStore | zarr.FetchStore | zarr.Readable,
  options: FromOmeZarrOptions & { kind: "scene" },
): Promise<NgffScene>;
export function fromOmeZarr(
  store: string | MemoryStore | zarr.FetchStore | zarr.Readable,
  options: FromOmeZarrOptions & { kind: "transformation" },
): Promise<V06Transform>;
export function fromOmeZarr(
  store: string | MemoryStore | zarr.FetchStore | zarr.Readable,
  options?: FromOmeZarrOptions & { kind?: "multiscales" },
): Promise<NgffMultiscales>;
export async function fromOmeZarr(
  // Also accepts FileSystemStore, ZipFileStore, or any zarrita Readable store
  store: string | MemoryStore | zarr.FetchStore | zarr.Readable,
  options: FromOmeZarrOptions = {},
): Promise<NgffMultiscales | NgffScene | V06Transform> {
  if (options.path !== undefined) {
    // Refused before the Hub is asked for anything.
    checkPathBelowRoot(options.path);
  }
  if (typeof store === "string" && isHfLocation(store, options.hf)) {
    // Opened once, first: a path below it and the images of a scene are read
    // through this store, with its token, pinned commit and signed URLs.
    store = await createHfStore(store, options.hf);
  }
  if (
    typeof store === "string" &&
    isOzxPath(store) &&
    !/^https?:\/\//.test(store)
  ) {
    // A file-backed Blob: the archive is range-read, not loaded whole. Opened
    // first, so paths below it name entries of the archive.
    const { openAsBlob } = await import("node:fs");
    const { ZipFileStore } = await import("@zarrita/storage");
    store = ZipFileStore.fromBlob(await openAsBlob(store)) as zarr.Readable;
  }
  if (options.path !== undefined) {
    const { path, ...rest } = options;
    const read = fromOmeZarr as (
      store: string | zarr.Readable,
      options: FromOmeZarrOptions,
    ) => Promise<NgffMultiscales | NgffScene | V06Transform>;
    return await read(childStore(store as string | zarr.Readable, path), rest);
  }
  const validate = options.validate ?? false;
  const requestedVersion = options.version;

  try {
    // Determine the appropriate store type based on the path
    let resolvedStore: MemoryStore | zarr.FetchStore | zarr.Readable;
    if (
      typeof store === "object" &&
      store !== null &&
      "get" in store &&
      typeof (store as zarr.Readable).get === "function"
    ) {
      // Duck-type check for zarrita Readable stores (e.g. TiffStore,
      // FetchStore, MemoryStore). One without range reads, such as a `Map`,
      // gets them, so its sharded arrays open.
      resolvedStore = ensureRangeReads(store as zarr.Readable);
    } else if (store instanceof Map || store instanceof zarr.FetchStore) {
      // Defensive fallback for Map/FetchStore (normally caught by duck-type check above)
      resolvedStore = ensureRangeReads(store);
    } else if (
      typeof store === "string" &&
      (store.startsWith("http://") || store.startsWith("https://"))
    ) {
      // Use FetchStore for HTTP/HTTPS URLs
      resolvedStore = new zarr.FetchStore(store);
    } else {
      // Only strings (local paths) reach this branch
      const storePath = store as string;

      // For local paths, check if we're in a browser environment
      if (typeof window !== "undefined") {
        throw new Error(
          "Local file paths are not supported in browser environments. Use HTTP/HTTPS URLs instead.",
        );
      }

      // Use dynamic import for FileSystemStore, ZipFileStore in Node.js environments
      try {
        const { FileSystemStore, ZipFileStore } =
          await import("@zarrita/storage");
        if (store instanceof FileSystemStore || store instanceof ZipFileStore) {
          resolvedStore = store as unknown as zarr.Readable;
        } else {
          // Normalize the path for cross-platform compatibility
          const normalizedPath = storePath.replace(/^\/([A-Za-z]:)/, "$1");
          resolvedStore = new FileSystemStore(
            normalizedPath,
          ) as unknown as zarr.Readable;
        }
      } catch (error) {
        throw new Error(
          `Failed to load FileSystemStore: ${error}. Use HTTP/HTTPS URLs for browser compatibility.`,
        );
      }
    }

    // Try to use consolidated metadata for better performance: the Zarr v3
    // block in the root `zarr.json`, as the writers emit, or a v2 `.zmetadata`.
    let optimizedStore: zarr.Readable | zarr.Listable<zarr.Readable>;
    try {
      optimizedStore = await zarr.withMaybeConsolidatedMetadata(
        resolvedStore as zarr.AsyncReadable,
      );
    } catch (error) {
      // A refusal by the Hub is not a store without consolidated metadata.
      if (error instanceof HfHubError) throw error;
      optimizedStore = resolvedStore as zarr.Readable;
    }

    const root = await zarr.open(optimizedStore as zarr.Readable, {
      kind: "group",
    });
    const attrs = root.attrs as unknown;
    const rootAttrs = attrs as Record<string, unknown>;

    // A scene group is read with the images its transformations reference,
    // each below the path or URL the caller passed, or below its path in the
    // store object, such as a MemoryStore or a zipped `.ozx` store.
    if (hasSceneMetadata(rootAttrs)) {
      if (options.kind !== "scene") {
        throw new Error(
          `'${store}' holds a scene; read it with fromOmeZarr(store, { kind: "scene" }).`,
        );
      }
      return await readScene(
        typeof store === "string" ? store : resolvedStore,
        resolvedStore,
        rootAttrs,
        fromOmeZarr,
        options,
      );
    }
    if (hasTransformationMetadata(rootAttrs)) {
      if (options.kind !== "transformation") {
        throw new Error(
          `'${store}' holds a transformation; read it with fromOmeZarr(store, { kind: "transformation" }).`,
        );
      }
      return await readTransformation(resolvedStore, rootAttrs, options);
    }
    if (options.kind === "scene") {
      throw new Error(
        `'${store}' holds no scene: the root group carries no 'ome.scene' entry.`,
      );
    }
    if (options.kind === "transformation") {
      throw new Error(
        `'${store}' holds no transformation: the root group carries no 'ome.coordinateTransformations' entry of its own.`,
      );
    }

    // Handle both v0.4 (multiscales at root) and v0.5 (multiscales under "ome")
    const hasOmeWrapper = "ome" in rootAttrs;
    const multiscalesSource = hasOmeWrapper
      ? (rootAttrs.ome as Record<string, unknown>)
      : rootAttrs;

    if (!multiscalesSource.multiscales) {
      throw new Error("No multiscales metadata found in Zarr store");
    }

    // Detect version from attributes
    const detectedVersion = detectVersion(rootAttrs);

    // Validate version if requested. Treat the v0.6 family as equivalent so a
    // store still tagged with one of the historical pre-release tags
    // `0.6.dev4` or `0.6rc0` that earlier releases wrote satisfies a
    // requested version of `"0.6"` (and vice versa).
    if (validate && requestedVersion) {
      const versionsMatch =
        detectedVersion === requestedVersion ||
        (isV06Version(detectedVersion) && isV06Version(requestedVersion));
      if (!versionsMatch) {
        throw new Error(
          `Expected OME-Zarr version ${requestedVersion}, but found ${detectedVersion}`,
        );
      }
    }

    if (validate) {
      const problems = await storeProblems(
        root as zarr.Group<zarr.Readable>,
        detectedVersion,
      );
      if (problems.length > 0) {
        throw new ValidationError(problems);
      }
    }

    // Parse metadata using version-specific function. The v0.6 reader handles
    // `0.6`, the historical `0.6.dev4` / `0.6rc0` on-disk tags that earlier
    // releases wrote, and `0.9.dev1`, which uses the same coordinate-system
    // layout.
    let result;
    if (
      isV06Version(detectedVersion) ||
      detectedVersion === NgffVersion.V09dev1
    ) {
      result = await fromZarrAttrsV06(rootAttrs, resolvedStore, validate);
      // The v0.6 parser records `0.6`, which is right for the whole 0.6
      // family but not for a 0.9.dev1 store: that string is the on-disk
      // version, and callers inspect `metadata.version` to tell them apart.
      if (detectedVersion === NgffVersion.V09dev1) {
        result.metadata.version = NgffVersion.V09dev1;
      }
    } else if (detectedVersion === NgffVersion.V05) {
      result = await fromZarrAttrsV05(rootAttrs, resolvedStore, validate);
    } else {
      result = await fromZarrAttrsV04(rootAttrs, resolvedStore, validate);
    }

    const { metadata, images } = result;

    // Extract method metadata from the multiscales metadata
    const multiscalesArray = multiscalesSource.multiscales as unknown[];
    const multiscalesMetadata = multiscalesArray[0] as Record<string, unknown>;
    const { method, methodType, methodMetadata } =
      extractMethodMetadata(multiscalesMetadata);

    // Update metadata with method information
    if (methodType) {
      metadata.type = methodType;
    }
    if (methodMetadata) {
      metadata.metadata = methodMetadata;
    }

    return new NgffMultiscales({
      images,
      metadata,
      scaleFactors: undefined,
      method,
      chunks: undefined,
    });
  } catch (error) {
    if (error instanceof ValidationError || error instanceof HfHubError) {
      throw error;
    }
    throw new Error(
      `Failed to read OME-Zarr: ${
        error instanceof Error ? error.message : String(error)
      }`,
      { cause: error },
    );
  }
}

/** @deprecated Use {@link fromOmeZarr} instead. */
export const fromNgffZarr = fromOmeZarr;

/**
 * @deprecated Unused by this package and always reads over HTTP with a
 * `FetchStore`, even for local paths. Use {@link fromOmeZarr} and index the
 * returned image's `data` instead.
 */
export async function readArrayData(
  storePath: string,
  arrayPath: string,
  selection?: (number | null)[],
): Promise<unknown> {
  try {
    const store = isHfLocation(storePath)
      ? await createHfStore(storePath)
      : new zarr.FetchStore(storePath);
    const root = zarr.root(store);

    // Try to open as zarr v2 first, then v3 if that fails
    let zarrArray;
    try {
      zarrArray = await zarr.open.v2(root.resolve(arrayPath), {
        kind: "array",
      });
    } catch (v2Error) {
      // A refusal by the Hub is not an array of the other format.
      if (v2Error instanceof HfHubError) throw v2Error;
      try {
        zarrArray = await zarr.open.v3(root.resolve(arrayPath), {
          kind: "array",
        });
      } catch (v3Error) {
        if (v3Error instanceof HfHubError) throw v3Error;
        throw new Error(
          `Failed to open zarr array ${arrayPath} as either v2 or v3 format. v2 error: ${v2Error}. v3 error: ${v3Error}`,
        );
      }
    }

    if (selection) {
      return await zarrGet(zarrArray, selection);
    } else {
      return await zarrGet(zarrArray);
    }
  } catch (error) {
    if (error instanceof HfHubError) {
      throw error;
    }
    throw new Error(
      `Failed to read array data: ${
        error instanceof Error ? error.message : String(error)
      }`,
    );
  }
}
