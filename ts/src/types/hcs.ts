// SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC
// SPDX-License-Identifier: MIT
import type { NgffMultiscales } from "./multiscales.ts";
import type {
  PlateAcquisition,
  PlateColumn,
  PlateRow,
  PlateWell,
  WellImage,
} from "../schemas/index.ts";
import * as zarr from "zarrita";
import { isPathBelowRoot } from "../utils/store_below.ts";
import { ValidationError, wellProblems } from "../utils/validate.ts";

export interface LRUCacheOptions {
  maxSize: number;
}

export class LRUCache<K, V> {
  private cache: Map<K, V>;
  private readonly maxSize: number;

  constructor(options: LRUCacheOptions) {
    this.cache = new Map();
    this.maxSize = options.maxSize;
  }

  get(key: K): V | undefined {
    const value = this.cache.get(key);
    if (value !== undefined) {
      // Move to end (most recently used)
      this.cache.delete(key);
      this.cache.set(key, value);
    }
    return value;
  }

  set(key: K, value: V): void {
    if (this.cache.has(key)) {
      // Update existing item
      this.cache.delete(key);
    } else if (this.cache.size >= this.maxSize) {
      // Remove least recently used item
      const firstKey = this.cache.keys().next().value;
      if (firstKey !== undefined) {
        this.cache.delete(firstKey);
      }
    }
    this.cache.set(key, value);
  }

  has(key: K): boolean {
    return this.cache.has(key);
  }

  clear(): void {
    this.cache.clear();
  }
}

export interface PlateMetadata {
  columns: PlateColumn[];
  rows: PlateRow[];
  wells: PlateWell[];
  version: string;
  acquisitions?: PlateAcquisition[] | undefined;
  field_count?: number | undefined;
  name?: string | undefined;
}

export interface WellMetadata {
  images: WellImage[];
  version: string;
}

export interface HCSPlateOptions {
  store: string | object;
  metadata: PlateMetadata;
  wellCacheSize?: number | undefined;
  imageCacheSize?: number | undefined;
  /**
   * When `true`, each well's structural rules run as it is first loaded via
   * {@link HCSPlate.getWell}. Defaults to `false`, leaving the read path
   * unvalidated. Set by `fromHcsZarr` when its own `validate` flag is enabled.
   */
  validate?: boolean | undefined;
}

export interface HCSWellOptions {
  store: string | object;
  wellPath: string;
  plateMetadata: PlateWell;
  wellGroupMetadata: WellMetadata;
  imageCacheSize?: number | undefined;
}

export class HCSWell {
  private readonly store: string | object;
  public readonly path: string;
  public readonly plateMetadata: PlateWell;
  public readonly metadata: WellMetadata;
  private readonly _images: LRUCache<string, NgffMultiscales>;

  constructor(options: HCSWellOptions) {
    this.store = options.store;
    this.path = options.wellPath;
    this.plateMetadata = { ...options.plateMetadata };
    this.metadata = {
      images: [...options.wellGroupMetadata.images],
      version: options.wellGroupMetadata.version,
    };

    const imageCacheSize = options.imageCacheSize ?? 100;
    this._images = new LRUCache<string, NgffMultiscales>({
      maxSize: imageCacheSize,
    });
  }

  get rowIndex(): number {
    return this.plateMetadata.rowIndex;
  }

  get columnIndex(): number {
    return this.plateMetadata.columnIndex;
  }

  get images(): WellImage[] {
    return [...this.metadata.images];
  }

  async getImage(fieldIndex: number = 0): Promise<NgffMultiscales | null> {
    if (fieldIndex < 0 || fieldIndex >= this.metadata.images.length) {
      return null;
    }

    const imageMeta = this.metadata.images[fieldIndex];
    checkBelow(imageMeta.path, "well group");
    const imagePath = `${this.path}/${imageMeta.path}`;

    // Check cache first
    const cached = this._images.get(imagePath);
    if (cached) {
      return cached;
    }

    // Load the image using fromOmeZarr
    const { fromOmeZarr } = await import("../io/from_ngff_zarr.ts");

    let fullImagePath: string;
    if (typeof this.store === "string") {
      // If store is a path string, append the image path
      fullImagePath = `${this.store}/${this.path}/${imageMeta.path}`;
    } else {
      // For other store types, we need to handle differently
      // This would need to be adapted based on the specific store type
      throw new Error("Non-string store types not yet implemented for HCS");
    }

    try {
      const multiscales = await fromOmeZarr(fullImagePath);
      this._images.set(imagePath, multiscales);
      return multiscales;
    } catch (error) {
      console.error(`Failed to load image at ${fullImagePath}:`, error);
      return null;
    }
  }

  getImageByAcquisition(
    acquisitionId: number,
    fieldIndex: number = 0,
  ): Promise<NgffMultiscales | null> {
    // Find images for the specified acquisition
    const acquisitionImages = this.metadata.images.filter(
      (img) => img.acquisition === acquisitionId,
    );

    if (fieldIndex < 0 || fieldIndex >= acquisitionImages.length) {
      return Promise.resolve(null);
    }

    // Find the actual image index in the full list
    const targetImage = acquisitionImages[fieldIndex];
    const actualIndex = this.metadata.images.indexOf(targetImage);

    return this.getImage(actualIndex);
  }

  /**
   * Load a well from a zarr store. With `plateAttributes`, the well's own
   * metadata is checked first, with the plate's beside it.
   */
  static async fromStore(
    store: string | object,
    wellPath: string,
    wellMetadata: PlateWell,
    imageCacheSize?: number | undefined,
    plateAttributes?: Record<string, unknown> | undefined,
  ): Promise<HCSWell> {
    checkBelow(wellPath, "plate group");
    const group = await zarr.open(
      zarr.root(await readableStore(store)).resolve(wellPath),
      { kind: "group" },
    );
    const attributes = group.attrs as Record<string, unknown>;
    if (plateAttributes !== undefined) {
      const problems = await wellProblems(
        attributes,
        plateAttributes,
        String(
          (isRecord(plateAttributes.ome)
            ? plateAttributes.ome
            : plateAttributes
          ).version ?? "0.4",
        ),
        wellPath,
      );
      if (problems.length > 0) {
        throw new ValidationError(problems);
      }
    }
    const ome = isRecord(attributes.ome) ? attributes.ome : undefined;
    const well = isRecord(ome?.well)
      ? ome.well
      : isRecord(attributes.well)
        ? attributes.well
        : {};
    const images: WellImage[] = (Array.isArray(well.images) ? well.images : [])
      .filter(
        (image): image is Record<string, unknown> =>
          isRecord(image) && typeof image.path === "string",
      )
      .map((image) => ({
        path: image.path as string,
        ...(Number.isInteger(image.acquisition)
          ? { acquisition: image.acquisition as number }
          : {}),
      }));
    // The version is at the ome level from 0.5, in the well dict in 0.4.
    const version =
      typeof ome?.version === "string"
        ? ome.version
        : typeof well.version === "string"
          ? well.version
          : "0.4";

    return new HCSWell({
      store,
      wellPath,
      plateMetadata: wellMetadata,
      wellGroupMetadata: { images, version },
      imageCacheSize,
    });
  }
}

/** Reject a path from the store's metadata that leaves its `parent` group. */
function checkBelow(path: string, parent: string): void {
  if (!isPathBelowRoot(path)) {
    throw new Error(
      `Image path '${path}' must be a relative path below the ${parent}.`,
    );
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** A zarrita store for `store`: a local path, an HTTP(S) URL, or a store. */
async function readableStore(store: string | object): Promise<zarr.Readable> {
  if (typeof store !== "string") {
    return store as zarr.Readable;
  }
  if (/^https?:\/\//.test(store)) {
    return new zarr.FetchStore(store);
  }
  const { FileSystemStore } = await import("@zarrita/storage");
  return new FileSystemStore(store) as unknown as zarr.Readable;
}

export class HCSPlate {
  private readonly store: string | object;
  public readonly metadata: PlateMetadata;
  private readonly _wells: LRUCache<string, HCSWell>;
  private readonly imageCacheSize: number | undefined;
  private readonly _validate: boolean;

  constructor(options: HCSPlateOptions) {
    this.store = options.store;
    this.metadata = {
      columns: [...options.metadata.columns],
      rows: [...options.metadata.rows],
      wells: [...options.metadata.wells],
      version: options.metadata.version,
      acquisitions: options.metadata.acquisitions
        ? [...options.metadata.acquisitions]
        : undefined,
      field_count: options.metadata.field_count,
      name: options.metadata.name,
    };
    this.imageCacheSize = options.imageCacheSize;
    this._validate = options.validate ?? false;

    const wellCacheSize = options.wellCacheSize ?? 500;
    this._wells = new LRUCache<string, HCSWell>({ maxSize: wellCacheSize });
  }

  get name(): string | undefined {
    return this.metadata.name;
  }

  get rows(): PlateRow[] {
    return [...this.metadata.rows];
  }

  get columns(): PlateColumn[] {
    return [...this.metadata.columns];
  }

  get wells(): PlateWell[] {
    return [...this.metadata.wells];
  }

  get acquisitions(): PlateAcquisition[] | undefined {
    return this.metadata.acquisitions
      ? [...this.metadata.acquisitions]
      : undefined;
  }

  get fieldCount(): number | undefined {
    return this.metadata.field_count;
  }

  async getWell(rowName: string, columnName: string): Promise<HCSWell | null> {
    const wellPath = `${rowName}/${columnName}`;

    // Check if well exists in metadata
    const wellMeta = this.metadata.wells.find((well) => well.path === wellPath);
    if (!wellMeta) {
      return null;
    }

    // Check cache first
    const cached = this._wells.get(wellPath);
    if (cached) {
      return cached;
    }

    // Load the well; with validation it is checked against the acquisitions
    // of this plate where it is first loaded, and the plate's own rules are
    // left to the check of the plate. A ValidationError propagates to the
    // caller rather than being swallowed as a load failure.
    let well: HCSWell;
    try {
      well = await HCSWell.fromStore(
        this.store,
        wellPath,
        wellMeta,
        this.imageCacheSize,
        this._validate
          ? {
              plate: { acquisitions: this.metadata.acquisitions },
              version: this.metadata.version,
            }
          : undefined,
      );
    } catch (error) {
      if (error instanceof ValidationError) throw error;
      console.error(`Failed to load well at ${wellPath}:`, error);
      return null;
    }

    this._wells.set(wellPath, well);
    return well;
  }

  getWellByIndices(
    rowIndex: number,
    columnIndex: number,
  ): Promise<HCSWell | null> {
    if (
      rowIndex < 0 ||
      rowIndex >= this.metadata.rows.length ||
      columnIndex < 0 ||
      columnIndex >= this.metadata.columns.length
    ) {
      return Promise.resolve(null);
    }

    const rowName = this.metadata.rows[rowIndex].name;
    const columnName = this.metadata.columns[columnIndex].name;
    return this.getWell(rowName, columnName);
  }
}
