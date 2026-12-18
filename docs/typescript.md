<!-- SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC -->
<!-- SPDX-License-Identifier: MIT -->
# 📘 TypeScript / JavaScript Interface

NGFF-Zarr provides a TypeScript implementation for working with OME-Zarr data structures in Node.js and browser environments. The TypeScript API mirrors the Python interface, providing a familiar and consistent experience across languages.

## ✨ Features

- 📘 **TypeScript-first**: Written in TypeScript, shipped with declarations
- 📦 **Universal compatibility**: Works in Node.js and browsers
- 🔍 **Type-safe**: Full TypeScript support with Zod schema validation
- 🗂️ **OME-Zarr support**: Read OME-Zarr v0.4, v0.5, and v0.6, and write v0.5 and v0.6 (v0.6 adds RFC-5 coordinate systems and transformations), plus the opt-in development version `0.9.dev1` which adopts RFC-3 (extended axis count, names, types and order)
- 🧪 **Well-tested**: Comprehensive test suite with browser validation
- 🏗️ **Mirrors Python API**: Familiar interfaces for Python users
- 📖 **Lazy loading**: Efficient handling of large datasets
- 🌐 **Web ready**: No filesystem dependencies, works with remote stores
- 🤗 **Hugging Face Hub**: Reads stores in model, dataset and Space repositories and Storage Buckets, from `hf://` URIs or Hub URLs

## 📦 Installation

### npm (Node.js and Bundlers)

For Node.js projects and bundlers such as Vite or webpack:

```bash
npm install @fideus-labs/ngff-zarr
```

```typescript
import * as ngffZarr from "@fideus-labs/ngff-zarr";
```

The codec worker ships as a separate file in `dist/workers/` and is spawned
with `new Worker(new URL("../workers/omero_codec_worker.js", import.meta.url), { type: "module" })`,
the form bundlers such as Vite and webpack 5 recognise as a worker entry
point and emit alongside your bundle without configuration.

### Browser (CDN)

For direct browser usage via CDN:

```html
<script type="module">
  import * as ngffZarr from "https://esm.sh/@fideus-labs/ngff-zarr";

  // Your code here
</script>
```

## 🚀 Quick Start

### Reading OME-Zarr Files

Read an OME-Zarr file and access the multiscale data:

```typescript
import { fromOmeZarr } from "@fideus-labs/ngff-zarr";

// Read from a local file (Node.js)
const multiscales = await fromOmeZarr("path/to/image.ome.zarr");

// Read from a remote URL (works in all environments)
const remoteMultiscales = await fromOmeZarr(
  "https://example.com/data.ome.zarr"
);

// Read from the Hugging Face Hub (works in all environments)
const hubMultiscales = await fromOmeZarr(
  "hf://datasets/my-org/my-dataset/image.ome.zarr"
);

// Access the image data
console.log(`Loaded ${multiscales.images.length} scale levels`);
console.log(`Image shape: ${multiscales.images[0].data.shape}`);
console.log(`Data type: ${multiscales.images[0].data.dtype}`);

// Access metadata
console.log(`Axes: ${JSON.stringify(multiscales.metadata.axes)}`);
console.log(`Version: ${multiscales.metadata.version}`);
```

### Validating OME-Zarr Metadata

Enable validation to ensure OME-Zarr files conform to the specification:

```typescript
import { fromOmeZarr } from "@fideus-labs/ngff-zarr";

// Validate during reading
const multiscales = await fromOmeZarr("image.ome.zarr", {
  validate: true,
});

// Specify expected version
const multiscalesV6 = await fromOmeZarr("image.ome.zarr", {
  validate: true,
  version: "0.6",
});
```

### Creating and Writing OME-Zarr Files

Create a simple OME-Zarr file from scratch:

```typescript
import {
  createAxis,
  createDataset,
  createMetadata,
  createMultiscales,
  createNgffImage,
  toOmeZarr,
} from "@fideus-labs/ngff-zarr";

// Create image data (256x256 grayscale)
const data = new Uint8Array(256 * 256);
for (let i = 0; i < data.length; i++) {
  data[i] = Math.floor(Math.random() * 256);
}

// Create an NgffImage with metadata
const image = createNgffImage(
  data.buffer,
  [256, 256],           // shape
  "uint8",              // dtype
  ["y", "x"],          // dimension names
  { y: 1.0, x: 1.0 },  // scale (pixel spacing)
  { y: 0.0, x: 0.0 }   // translation (origin)
);

// Create OME-Zarr metadata
const axes = [
  createAxis("y", "space", "micrometer"),
  createAxis("x", "space", "micrometer"),
];

const datasets = [
  createDataset(
    "0",                           // path
    [1.0, 1.0],                   // scale
    [0.0, 0.0]                    // translation
  ),
];

const metadata = createMetadata(axes, datasets, "my_image");

// Create multiscales container
const multiscales = createMultiscales([image], metadata);

// Write to OME-Zarr
await toOmeZarr("output.ome.zarr", multiscales);
```

### Generating Multiscale Pyramids

Create multiscale image pyramids with downsampling:

```typescript
import {
  createNgffImage,
  toMultiscales,
  toOmeZarr,
  Methods,
} from "@fideus-labs/ngff-zarr";

// Create base image
const data = new Uint8Array(512 * 512);
const image = createNgffImage(
  data.buffer,
  [512, 512],
  "uint8",
  ["y", "x"],
  { y: 1.0, x: 1.0 },
  { y: 0.0, x: 0.0 }
);

// Generate multiscale pyramid with 2x and 4x downsampling
const multiscales = await toMultiscales(image, {
  scaleFactors: [2, 4],
  method: Methods.ITKWASM_GAUSSIAN,
  chunks: 128,
});

// Write the pyramid
await toOmeZarr("pyramid.ome.zarr", multiscales);
```

### Displacement and coordinate fields (v0.6)

OME-Zarr v0.6 (RFC-5) stores displacement and coordinate fields as ordinary
multiscale images. The vector-component axis, in the channel position, carries
`type: "displacement"` (or `type: "coordinate"`) instead of `type: "channel"`.
Like a channel/component axis it is `discrete` (it indexes vector components
rather than a continuous coordinate). Set the type with the `axesTypes` option
of the image (`createNgffImage` / `toNgffImage`), which maps a dimension name to
its axis type:

```typescript
import {
  createNgffImage,
  toMultiscales,
  toOmeZarr,
} from "@fideus-labs/ngff-zarr";

// A 2-component displacement field over a yx image: the "c" dimension holds the
// (y, x) displacement vector, one component per output spatial axis.
const data = new Float32Array(2 * 256 * 256);
const field = await createNgffImage(
  data.buffer,
  [2, 256, 256],
  "float32",
  ["c", "y", "x"],
  { c: 1.0, y: 1.0, x: 1.0 },
  { c: 0.0, y: 0.0, x: 0.0 },
  "displacement_field",
  { c: "displacement" },
);

const multiscales = await toMultiscales(field);
await toOmeZarr("displacement.ome.zarr", multiscales, { version: "0.6" });
```

The axis type round-trips through reading and writing.

OME-Zarr v0.6 also models the `displacements` and `coordinates` coordinate
transformations (the `Displacements` and `Coordinates` types) that reference such
a field from a registered image. Like the other v0.6 transforms, they round-trip
through reading and writing.

A typed component axis says what the channels are; the transformation that
applies the field belongs to the image it moves, from that image's intrinsic
coordinate system. `declareFieldTransform` adds that entry, checked:

```typescript
import { declareFieldTransform } from "@fideus-labs/ngff-zarr";

// `image` declares an "intrinsic" and a "moving" system of the same axes; the
// field is the multiscale image group at "displacement_field".
const declared = declareFieldTransform(image, {
  path: "displacement_field",
  inputSystem: "intrinsic",
  outputSystem: "moving",
});
await toOmeZarr("warped.ome.zarr", declared, {
  version: "0.6",
  overwrite: false,
});
```

Write the field group first, then the image with `overwrite: false`.

See [RFC-5: Coordinate Systems and Transformations](./rfc5.md) for the full
transformation model, including how to write an image and its transformation
(an affine, or a displacement/coordinate field) into a single store.

## 🌍 Platform Support

### Node.js

Compatible with Node.js 22.18, 24.11, and newer, as an ES module:

```typescript
import { fromOmeZarr } from "@fideus-labs/ngff-zarr";

const multiscales = await fromOmeZarr("./data.ome.zarr");
```

### Browser

Works in modern browsers with ES modules:

```html
<!DOCTYPE html>
<html>
<head>
  <title>OME-Zarr in Browser</title>
</head>
<body>
  <script type="module">
    import { fromOmeZarr } from "https://esm.sh/@fideus-labs/ngff-zarr";

    // Load from remote URL
    const multiscales = await fromOmeZarr(
      "https://example.com/data.ome.zarr"
    );

    console.log("Loaded:", multiscales.images.length, "scales");
  </script>
</body>
</html>
```

**Browser Limitations:**
- Cannot read from local filesystem (use HTTP URLs instead)
- FileSystemStore is not available in browsers
- Use FetchStore for remote data access

## 📚 API Reference

### Core Types

#### `NgffImage`

Represents a single-scale image with associated metadata:

```typescript
interface NgffImage {
  data: DaskArray;              // Lazy array data
  dims: string[];               // Dimension names ["t", "c", "z", "y", "x"]
  scale: Record<string, number>; // Pixel spacing per dimension
  translation: Record<string, number>; // Origin offset
  name?: string;                 // Optional image name
  axesUnits?: Record<string, Units>; // Optional units per axis
}
```

**Example:**
```typescript
import { createNgffImage } from "@fideus-labs/ngff-zarr";

const image = createNgffImage(
  arrayBuffer,
  [100, 100],
  "uint16",
  ["y", "x"],
  { y: 0.5, x: 0.5 },
  { y: 0.0, x: 0.0 }
);
```

#### `NgffMultiscales`

Container for multiple resolution levels:

```typescript
interface NgffMultiscales {
  images: NgffImage[];          // Array of scale levels
  metadata: Metadata;           // OME-Zarr metadata
  scaleFactors?: (number | Record<string, number>)[]; // Scale factors
  method?: Methods;             // Downsampling method
  chunks?: Record<string, number>; // Chunk sizes
}
```

#### `Metadata`

OME-Zarr metadata structure:

```typescript
interface Metadata {
  axes: Axis[];                 // Dimension definitions
  datasets: Dataset[];          // Scale level paths and transforms
  coordinateTransformations?: CoordinateTransformation[];
  name?: string;
  version?: "0.4" | "0.5" | "0.6";
  type?: string;                // Downsampling method type
  metadata?: Record<string, unknown>;
}
```

#### `Axis`

Dimension axis definition:

```typescript
interface Axis {
  name: string;                 // "t", "c", "z", "y", "x"
  type?: "time" | "channel" | "space";
  unit?: Units;                 // UDUNITS-2 identifier
}
```

### I/O Functions

#### `fromOmeZarr()`

Read an OME-Zarr file:

```typescript
async function fromOmeZarr(
  store: string | MemoryStore | FetchStore,
  options?: {
    validate?: boolean;
    version?: "0.4" | "0.5" | "0.6" | "0.9.dev1";
    hf?: HfStoreOptions;
  }
): Promise<NgffMultiscales>
```

**Parameters:**
- `store`: Path to OME-Zarr (string), URL (string), Hugging Face location
  (`hf://` URI or Hub URL), or Zarr store object
- `options.validate`: Enable metadata validation (default: false)
- `options.version`: Expected OME-Zarr version
- `options.hf`: Token, revision and retry options for a Hugging Face location;
  see [Reading from Hugging Face](#reading-from-hugging-face)

**Returns:** `NgffMultiscales` object with all scale levels

**Example:**
```typescript
// Basic reading
const ms = await fromOmeZarr("data.ome.zarr");

// With validation
const validatedMs = await fromOmeZarr("data.ome.zarr", {
  validate: true,
  version: "0.6",
});

// From URL
const remoteMs = await fromOmeZarr("https://example.com/data.ome.zarr");
```

#### `toOmeZarr()`

Write an NgffMultiscales object to OME-Zarr:

```typescript
async function toOmeZarr(
  store: string,
  multiscales: NgffMultiscales,
  options?: {
    version?: "0.4" | "0.5" | "0.6" | "0.9.dev1";
    chunksPerShard?: number | number[] | Record<string, number>;
    consolidateMetadata?: boolean;
  }
): Promise<void>
```

**Parameters:**
- `store`: Output path for OME-Zarr
- `multiscales`: NgffMultiscales object to write
- `options.version`: OME-Zarr version (default: "0.5"). For a `.ozx` path
  it must be a version stored in Zarr v3 -- "0.5", "0.6" or "0.9.dev1"
- `options.chunksPerShard`: Store each block of chunks as one Zarr v3 shard --
  how many chunks a shard spans: one count for every axis, one per axis in
  order, or per axis name (an axis left out spans 1). v0.5 and later. Omitted,
  a directory store is not sharded, while a `.ozx` path is sharded 2 chunks a
  shard along every axis
- `options.consolidateMetadata`: Inline every array's metadata into the root
  `zarr.json` (default: `true`)

**Example:**
```typescript
// Basic writing
await toOmeZarr("output.ome.zarr", multiscales);

// With version specification
await toOmeZarr("output.ome.zarr", multiscales, { version: "0.6" });

// With sharding (v0.5)
await toOmeZarr("output.ome.zarr", multiscales, {
  version: "0.5",
  chunksPerShard: { z: 2, y: 2, x: 2 },
});
```

**Sharding.** A shard spans `chunksPerShard` chunks along each axis, held to
the fewest whole chunks that cover the axis -- the same grid the Python writer
lays out for the same request. The chunks keep their codecs inside the
`sharding_indexed` codec, whose index is checksummed with `crc32c` as
zarr-python and zarrs write it. Shards are encoded on the codec workers, a
whole shard per write. `fromOmeZarr` reads sharded stores back through the
same workers, fetching a shard's index and then only the chunks a selection
touches; an in-memory `Map` store works too.

**Consolidated metadata.** By default the writer finishes by inlining every
array's `zarr.json` into the root group's own `zarr.json`. A reader that
understands the block resolves the whole hierarchy from that one document
instead of one request per scale level, which matters most over HTTP and for
RFC-9 archives. zarr-python is such a reader, and so is the Python package,
which consolidates every store it writes -- writing the block keeps the two
implementations' output equivalent. `fromOmeZarr` is one as well: it
resolves every scale level's array from the root document.

Some backends run their own consolidation and reject the block -- Icechunk is
the motivating case -- so it can be turned off:

```typescript
await toOmeZarr("output.ome.zarr", multiscales, {
  consolidateMetadata: false,
});
```

The flag governs the root document alone; the arrays are written identically
either way. Re-writing a consolidated store with `consolidateMetadata: false`
leaves it unconsolidated rather than stale, because a Zarr v3 write replaces
the root document wholesale. `toOmeZarrOzx` / `toOmeZarrOzxData` accept the
same option for RFC-9 archives. This mirrors the Python package's
`to_ome_zarr(..., consolidate_metadata=False)`.

**OME-Zarr Zip (`.ozx`) archives.** A `.ozx` output path writes an
[RFC-9](https://ngff.openmicroscopy.org/rfc/9/index.html) zipped OME-Zarr:
the store is built in memory and packed into a single ZIP with the root
`zarr.json` as its first entry and the OME-Zarr version in the ZIP comment.
RFC-9 is defined on Zarr v3, so any version stored in Zarr v3 can be zipped --
"0.5" (the default), "0.6" or "0.9.dev1" -- while "0.4" (Zarr v2) throws. The
archive carries the same root document a directory store at that version
would, so a v0.6 archive keeps its RFC-5 coordinate systems and transforms.
`chunksPerShard` shards an archive's arrays as it does a directory store's;
its entries are stored uncompressed, so a reader range-reads single chunks out
of a shard. As in the Python writer, an archive is sharded by default: a shard
spans 2 chunks along every axis unless `chunksPerShard` says otherwise.

```typescript
// v0.5 archive (default)
await toOmeZarr("output.ozx", multiscales);

// v0.6 archive
await toOmeZarr("output.ozx", multiscales, { version: "0.6" });

// The ZIP bytes without touching the filesystem (browsers, downloads)
import { toOmeZarrOzxData } from "@fideus-labs/ngff-zarr";
const zipData = await toOmeZarrOzxData(multiscales, { version: "0.6" });
```

Read an archive back with `fromOmeZarr` and zarrita's `ZipFileStore`:

```typescript
import { ZipFileStore } from "@zarrita/storage";

const store = ZipFileStore.fromBlob(new Blob([zipData]));
const multiscales = await fromOmeZarr(store, { validate: true });
```

#### `toMultiscales()`

Generate multiscale pyramid from a single image:

```typescript
async function toMultiscales(
  image: NgffImage,
  options?: {
    scaleFactors?: (number | Record<string, number>)[];
    method?: Methods;
    chunks?: number | number[] | Record<string, number>;
  }
): Promise<NgffMultiscales>
```

**Parameters:**
- `image`: Base NgffImage to downsample
- `options.scaleFactors`: Downsampling factors (default: [2, 4])
- `options.method`: Downsampling method (default: ITKWASM_GAUSSIAN)
- `options.chunks`: Chunk sizes for output

**Returns:** NgffMultiscales with generated pyramid levels

Axes are normalized to the OME-Zarr order, time then channel then space, so a
non-canonical input such as `(z, y, c, x)` yields `(c, z, y, x)` and the data is
reordered with it. An axis model outside the `(t, c, z, y, x)` vocabulary is
left alone: it carries no spec ordering to normalize to. A positional `chunks`
array indexes the dims you passed and follows them through the reordering.

**Example:**
```typescript
// Basic pyramid generation
const ms = await toMultiscales(image);

// Custom scale factors
const ms2 = await toMultiscales(image, {
  scaleFactors: [2, 4, 8],
  method: Methods.ITKWASM_GAUSSIAN,
});

// With custom chunks
const ms3 = await toMultiscales(image, {
  scaleFactors: [{ x: 2, y: 2 }, { x: 4, y: 4 }],
  chunks: 256,
});
```

### Factory Functions

#### `createNgffImage()`

Create an NgffImage from raw data:

```typescript
function createNgffImage(
  buffer: ArrayBuffer,
  shape: number[],
  dtype: string,
  dims: string[],
  scale: Record<string, number>,
  translation: Record<string, number>,
  name?: string
): NgffImage
```

#### `createAxis()`

Create an axis definition:

```typescript
function createAxis(
  name: string,
  type: "time" | "channel" | "space",
  unit?: Units
): Axis
```

#### `createDataset()`

Create a dataset entry:

```typescript
function createDataset(
  path: string,
  scale: number[],
  translation: number[]
): Dataset
```

#### `createMetadata()`

Create OME-Zarr metadata:

```typescript
function createMetadata(
  axes: Axis[],
  datasets: Dataset[],
  name?: string
): Metadata
```

#### `createMultiscales()`

Create an NgffMultiscales container:

```typescript
function createMultiscales(
  images: NgffImage[],
  metadata: Metadata,
  scaleFactors?: (number | Record<string, number>)[],
  method?: Methods
): NgffMultiscales
```

### Validation

#### Schema Validation with Zod

The package includes Zod schemas for runtime validation:

```typescript
import {
  MetadataSchema,
  NgffImageSchema,
  MultiscalesSchema,
  validateMetadata,
} from "@fideus-labs/ngff-zarr";

// Validate metadata
const metadata = { axes: [...], datasets: [...] };
const validated = MetadataSchema.parse(metadata);

// Safe parsing (returns result object)
const result = MetadataSchema.safeParse(metadata);
if (result.success) {
  console.log("Valid metadata:", result.data);
} else {
  console.error("Validation errors:", result.error.issues);
}

// Utility function
const validMetadata = validateMetadata(metadata);
```

### Downsampling Methods

Available downsampling methods via the `Methods` enum:

```typescript
enum Methods {
  ITKWASM_GAUSSIAN = "itkwasm_gaussian",        // Gaussian smoothing (default)
  ITKWASM_BIN_SHRINK = "itkwasm_bin_shrink",    // Bin shrinking
  ITKWASM_LABEL_IMAGE = "itkwasm_label_image",  // Label-aware downsampling
}
```

**Example:**
```typescript
import { toMultiscales, Methods } from "@fideus-labs/ngff-zarr";

const pyramid = await toMultiscales(image, {
  method: Methods.ITKWASM_GAUSSIAN,
  scaleFactors: [2, 4],
});
```

## 💡 Examples

### Example 1: Convert Image Format

Read an image and convert to OME-Zarr:

```typescript
import {
  itkImageToNgffImage,
  toMultiscales,
  toOmeZarr,
} from "@fideus-labs/ngff-zarr";

// Load image using itk-wasm
const itkImage = await loadImageFromFile("input.png");

// Convert to NgffImage
const ngffImage = await itkImageToNgffImage(itkImage);

// Generate pyramid
const multiscales = await toMultiscales(ngffImage);

// Write to OME-Zarr
await toOmeZarr("output.ome.zarr", multiscales);
```

### Example 2: Process Remote Data

Work with remote OME-Zarr files:

```typescript
import { fromOmeZarr } from "@fideus-labs/ngff-zarr";

// Read from S3 or other HTTP-accessible storage
const multiscales = await fromOmeZarr(
  "https://s3.amazonaws.com/bucket/data.ome.zarr"
);

// Access the highest resolution
const fullRes = multiscales.images[0];
console.log(`Shape: ${fullRes.data.shape}`);
console.log(`Spacing: ${JSON.stringify(fullRes.scale)}`);

// Access a lower resolution
const lowRes = multiscales.images[multiscales.images.length - 1];
console.log(`Low-res shape: ${lowRes.data.shape}`);
```

### Example 3: Metadata Inspection

Examine OME-Zarr metadata:

```typescript
import { fromOmeZarr } from "@fideus-labs/ngff-zarr";

const multiscales = await fromOmeZarr("data.ome.zarr");

// Inspect axes
multiscales.metadata.axes.forEach(axis => {
  console.log(`Axis ${axis.name}: type=${axis.type}, unit=${axis.unit}`);
});

// Inspect datasets
multiscales.metadata.datasets.forEach((dataset, i) => {
  console.log(`Scale ${i}: path=${dataset.path}`);
  dataset.coordinateTransformations.forEach(transform => {
    if (transform.type === "scale") {
      console.log(`  Scale: ${transform.scale}`);
    }
  });
});

// Check version
console.log(`OME-Zarr version: ${multiscales.metadata.version}`);
```

### Example 4: Custom Chunk Sizes

Control chunking for optimal performance:

```typescript
import {
  createNgffImage,
  toMultiscales,
  toOmeZarr,
} from "@fideus-labs/ngff-zarr";

const image = createNgffImage(
  buffer,
  [1024, 1024, 1024], // Large 3D volume
  "uint16",
  ["z", "y", "x"],
  { z: 1.0, y: 0.5, x: 0.5 },
  { z: 0.0, y: 0.0, x: 0.0 }
);

// Use smaller chunks for better streaming
const multiscales = await toMultiscales(image, {
  chunks: { z: 64, y: 128, x: 128 },
  scaleFactors: [2, 4, 8],
});

await toOmeZarr("large_volume.ome.zarr", multiscales);
```

### Example 5: TypeScript Type Safety

Leverage TypeScript's type system:

```typescript
import type {
  NgffImage,
  NgffMultiscales,
  Metadata,
  Axis,
} from "@fideus-labs/ngff-zarr";
import { fromOmeZarr, validateMetadata } from "@fideus-labs/ngff-zarr";

// Type-safe function
async function processImage(path: string): Promise<NgffMultiscales> {
  const multiscales: NgffMultiscales = await fromOmeZarr(path);

  // TypeScript knows the structure
  const axes: Axis[] = multiscales.metadata.axes;
  const firstImage: NgffImage = multiscales.images[0];

  return multiscales;
}

// Type-safe metadata validation
function ensureValidMetadata(metadata: unknown): Metadata {
  return validateMetadata(metadata);
}
```

### Example 6: JavaScript Usage

Pure JavaScript usage without TypeScript:

```javascript
// JavaScript (Node.js or browser)
import { fromOmeZarr, toOmeZarr, createNgffImage } from "@fideus-labs/ngff-zarr";

// Read OME-Zarr
const multiscales = await fromOmeZarr("data.ome.zarr");

// Create new image
const data = new Uint8Array(100 * 100);
const image = createNgffImage(
  data.buffer,
  [100, 100],
  "uint8",
  ["y", "x"],
  { y: 1.0, x: 1.0 },
  { y: 0.0, x: 0.0 }
);

// Write to OME-Zarr
await toOmeZarr("output.ome.zarr", image);
```

## 🔧 Advanced Usage

### Working with Different Store Types

```typescript
import * as zarr from "zarrita";
import { fromOmeZarr } from "@fideus-labs/ngff-zarr";

// Memory store
const memoryStore = new Map<string, Uint8Array>();
const ms1 = await fromOmeZarr(memoryStore);

// Fetch store (HTTP/HTTPS)
const fetchStore = new zarr.FetchStore("https://example.com/data.ome.zarr");
const ms2 = await fromOmeZarr(fetchStore);

// File system store (Node.js only)
import { FileSystemStore } from "@zarrita/storage";
const fsStore = new FileSystemStore("/path/to/data.ome.zarr");
const ms3 = await fromOmeZarr(fsStore);
```

### Reading from Hugging Face

`fromOmeZarr` reads OME-Zarr stores kept on the [Hugging Face Hub]: in model,
dataset and Space repositories and in [Storage Buckets], from browsers and from
Node.js. Pass an `hf://` URI, or the URL of the store as the Hub shows it:

```typescript
import { fromOmeZarr, zarrGet } from "@fideus-labs/ngff-zarr";

// An hf:// URI
const multiscales = await fromOmeZarr(
  "hf://fideus-labs/ome-zarr-rfc4-data/ome-zarr/mouse_allen_quadruped.ome.zarr",
);

// The address of the same store, pasted from the browser
const pasted = await fromOmeZarr(
  "https://huggingface.co/fideus-labs/ome-zarr-rfc4-data/tree/main/ome-zarr/mouse_allen_quadruped.ome.zarr",
);

const image = multiscales.images[0];
console.log(image.data.shape, image.data.dtype); // [132, 80, 114] "uint16"
const pixels = await zarrGet(image.data);
```

Hugging Face locations are read-only: `toOmeZarr` and an in-place
`upgradeOmeZarr` refuse them. To convert a store from the Hub, read it and
write it elsewhere, or pass `output` to `upgradeOmeZarr`. `upgradeOmeZarr` has
no `hf` option: for a private or gated repository, open the store with
`createHfStore(location, { token })` and pass that store as its input.

#### Locations

| Location | Reads |
|----------|-------|
| `hf://<namespace>/<name>/<path>` | A model repository, at `main` |
| `hf://datasets/<namespace>/<name>/<path>` | A dataset |
| `hf://spaces/<namespace>/<name>/<path>` | A Space |
| `hf://datasets/<namespace>/<name>@<revision>/<path>` | A branch, tag or commit of a repository of any type |
| `hf://buckets/<namespace>/<name>/<path>` | A Storage Bucket, which has no revisions |
| `https://huggingface.co/[datasets/\|spaces/]<namespace>/<name>/tree/<revision>/<path>` | A repository; `resolve`, `blob` and `raw` URLs are read alike |
| `https://huggingface.co/buckets/<namespace>/<name>/tree/<path>` | A bucket; `resolve` URLs are read alike |

The `<path>` is that of the store inside the repository, and is left out when
the store is the repository itself (`hf://datasets/my-org/my-dataset`). A
revision with a slash in it is percent-encoded (`@feature%2Fregistration`),
except `refs/pr/<number>` and `refs/convert/<name>`. A location that is not
valid, like a repository without a namespace, is refused before any request
is made. `isHfLocation()` tells whether a string is one, and
`parseHfLocation()` returns its parts.

An `https://huggingface.co/.../resolve/...` URL was read as a plain URL before
and still reads, now with what follows. Short `hf.co` links and addresses
without a scheme are not Hugging Face locations.

#### Options

The `hf` option of `fromOmeZarr`, and of `HCSPlate` and `HCSWell`, takes:

| Option | Default | Meaning |
|--------|---------|---------|
| `token` | none | An access token, or a function that returns one, for a private or gated repository |
| `revision` | `"main"` | The branch, tag or commit to read; overrides the one in the location |
| `pinRevision` | `true` | Resolve a branch or tag to its commit once, and read every file at that commit; when the Hub cannot answer, warn and read unpinned |
| `endpoint` | `https://huggingface.co` | The Hub to read from, an `http(s)` URL, for a mirror or a private Hub; URLs below it are then Hugging Face locations too |
| `maxRetries` | `3` | How often a request answered with 429 or 5xx is sent again |
| `maxSignedUrls` | `10000` | How many files are remembered with their signed download URL, or as served by the Hub without one |
| `onRateLimit` | none | Called with `{ resetSeconds, attempt }` before each wait for a rate limit to reset |
| `fetch` | global `fetch` | The `fetch` to send requests with; it must drop `Authorization` on a redirect to another origin (see [Tokens](#tokens)) |

`createHfStore()` takes the same options and returns the store itself: a
zarrita `FetchStore` to pass to `fromOmeZarr` or to zarrita, with the commit
that is read as `hfCommit`.

```typescript
import { createHfStore, fromOmeZarr } from "@fideus-labs/ngff-zarr";

const store = await createHfStore("hf://datasets/my-org/my-dataset", {
  token: () => sessionStorage.getItem("hf-token") ?? undefined,
  onRateLimit: ({ resetSeconds }) =>
    console.log(`Rate limited: reading on in ${resetSeconds} s`),
});
console.log(store.hfCommit); // the commit `main` was at when the store opened
const multiscales = await fromOmeZarr(store);
```

#### Tokens

A public repository needs no token. For a private or gated one, pass a token
that may read it as `hf.token`. The token is sent to the Hub alone: the Hub
answers most reads with a redirect to a signed URL on its CDN, and no request
to the CDN carries the token. The store sends the CDN no token itself, but the
first read of a file is redirected there by `fetch`, which must drop the
token on the way, as the Fetch standard asks. Browsers do (Chrome, Firefox
111 and Safari 16.1 or later), and so does the `fetch` of Node.js; a `fetch`
passed as `hf.fetch` must too. Cookies are never sent. A store reads only the
files below its location: a path in its metadata that would lead elsewhere on
the Hub (such as an encoded `%2e%2e`) throws, and is not sent.

In a browser, whatever the page holds its user can read. Use a
[fine-grained token] with read access to the repositories the page shows and
nothing else, never a token that can write, and prefer one the user enters over
one shipped with the page.

A store remembers the signed URLs of the files it has read until they expire,
about an hour, and reads those files again without asking the Hub: after the
user logs out or the token changes, open a new store. With an `http:`
`endpoint` the token travels in clear text; use one only on loopback or a
trusted network.

Leave the token out for public repositories. A request with a token is one the
browser asks permission for first, with a preflight request, for every file
that is read through the Hub.

#### Request counts and rate limits

The Hub [limits the requests] a client makes in a five-minute window, with a
higher limit for requests that carry a token. Reading a file takes one request
to the Hub. For a file stored with Xet or LFS, such as a chunk or a shard, the
Hub answers with a signed CDN URL that stays valid for about an hour. The store
remembers it, so further reads of the same file, like the index and the other
chunks of a shard, go to the CDN and do not count. A small file kept in git,
such as `zarr.json`, has no signed URL: each read of it is a request to the Hub.

- **Shard the store.** A read costs one request to the Hub per chunk file: per
  shard of a sharded store, per chunk of one that is not. Write stores for the
  Hub with `chunksPerShard` (`chunks_per_shard` in Python).
- **Pin a commit.** With `@<commit>` in the location, the read is reproducible
  and the request that resolves the branch is saved. Without it, a branch or
  tag is resolved once when the store opens, so a push during a read cannot mix
  two versions of the store. If that request is rate-limited or fails, the
  store warns and reads the branch as it moves: `store.hfCommit` is then
  `undefined`. Name the commit where the read must be reproducible.

When the limit is reached, the store waits for as long as the Hub says, calls
`onRateLimit`, and sends the request again, `maxRetries` times at most. A
`signal` passed to the read, as in `zarrGet(image.data, null, { signal })`,
ends the wait. A limit that resets more than 15 minutes later is not waited
for: the read throws `HfRateLimitError` at once, with the `resetSeconds` to
wait before reading again.

#### Errors

A chunk the repository does not hold reads as the fill value, as in any Zarr
store. A read that is refused never does: it throws an `HfHubError` with the
`status`, the Hub's error `code` and the `url` that was asked for.

| Error | When |
|-------|------|
| `HfHubError`, status 401 | The repository is private or gated and the token is missing or may not read it, or the repository does not exist |
| `HfHubError`, status 403 | The token may not read the repository |
| `HfHubError`, status 404, code `RevisionNotFound` | No such branch, tag or commit |
| `HfRateLimitError` (an `HfHubError`, status 429) | The rate limit was still exceeded after `maxRetries` waits, or resets more than 15 minutes later |

```typescript
import { fromOmeZarr, HfHubError } from "@fideus-labs/ngff-zarr";

try {
  await fromOmeZarr("hf://datasets/my-org/private-dataset", { hf: { token } });
} catch (error) {
  if (error instanceof HfHubError && error.status === 401) {
    // Ask for a token that may read the repository
  }
}
```

#### Storage Buckets

Reads from buckets go through the same store, without a revision to pin: a
store rewritten while it is read can be read partly old and partly new, as
from any mutable store, since an array keeps the shard indexes it has read. They
were checked in Chrome, Firefox and WebKit against a file of a public bucket:
ranges, the signed URLs and a missing file. A whole OME-Zarr store in a bucket
and a private bucket were not, for want of one: treat bucket reads as
experimental, and [report] what does not work.

### Converting Between OME-Zarr Versions

```typescript
import { fromOmeZarr, toOmeZarr } from "@fideus-labs/ngff-zarr";

// Convert from v0.4 to v0.5
const multiscales = await fromOmeZarr("data_v04.ome.zarr");
await toOmeZarr("data_v05.ome.zarr", multiscales, { version: "0.5" });
```

OME-Zarr 0.4 is stored as Zarr v2, which the TypeScript writer does not write:
`toOmeZarr` with `version: "0.4"` throws. Use the Python package to write 0.4.

### Upgrading OME-Zarr Store Versions

The conversion above re-reads and re-writes the entire pyramid. To change only
the *recorded specification version* of an existing store, `upgradeOmeZarr()`
mirrors the Python `upgrade_ome_zarr` and offers the same two modes:

```typescript
function upgradeOmeZarr(
  input: string | MemoryStore | FetchStore | Readable,
  options?: {
    output?: string | MemoryStore; // FetchStore is read-only, not a destination
    version?: "0.4" | "0.5" | "0.6" | "0.9.dev1"; // default "0.6"
    validate?: boolean;
    overwrite?: boolean; // write-to-new-store only; default true
  },
): Promise<void>;
```

**In-place, metadata-only.** When `output` is omitted (or resolves to the same
store as `input`) and the source and target share the same underlying Zarr
format -- 0.5 to 0.6, both Zarr v3 -- only the root group's `zarr.json` is
rewritten and every array chunk in the store is left byte-for-byte untouched,
avoiding the data loss of a naive "read, erase, re-write" upgrade. An in-place
upgrade that would cross the Zarr v2/v3 boundary
(OME-Zarr 0.4 to 0.5/0.6) throws with guidance to pass `output` instead.

```typescript
import {
  createAxis,
  createDataset,
  createMetadata,
  createMultiscales,
  createNgffImage,
  toOmeZarr,
  upgradeOmeZarr,
  type MemoryStore,
} from "@fideus-labs/ngff-zarr";

// Build a small image and write it to a MemoryStore at version 0.5 (Zarr v3).
const data = new Uint8Array(4 * 32 * 32);
const image = await createNgffImage(
  data.buffer,
  [4, 32, 32],
  "uint8",
  ["z", "y", "x"],
  { z: 1.0, y: 1.0, x: 1.0 },
  { z: 0.0, y: 0.0, x: 0.0 },
);
const axes = [
  createAxis("z", "space", "micrometer"),
  createAxis("y", "space", "micrometer"),
  createAxis("x", "space", "micrometer"),
];
const datasets = [createDataset("0", [1.0, 1.0, 1.0], [0.0, 0.0, 0.0])];
const multiscales = createMultiscales([image], createMetadata(axes, datasets));

const store: MemoryStore = new Map();
await toOmeZarr(store, multiscales, { version: "0.5" });

// Upgrade 0.5 -> 0.6 in place: only the root group's metadata is rewritten,
// leaving every array chunk in the store untouched.
await upgradeOmeZarr(store, { version: "0.6" });
```

**Write-to-new-store.** When `output` is a store distinct from `input`, the
source is read lazily and re-written to `output` at the requested version
through the standard write pipeline. Every transition to 0.5, 0.6 or 0.9.dev1
works in this mode whenever the target version can express the axis model (the
TypeScript writer does not write 0.4), and the source store is never mutated. An RFC-3 axis model is refused
below 0.9.dev1, so a store using one only converts upward.

```typescript
import { upgradeOmeZarr, type MemoryStore } from "@fideus-labs/ngff-zarr";

// `source` is an existing 0.4 store (e.g. a MemoryStore or FetchStore).
const target: MemoryStore = new Map();
await upgradeOmeZarr(source, { output: target, version: "0.6" });
```

In-place upgrade of a local **path** store is Node-only -- the browser build
ships no filesystem store -- while `MemoryStore` inputs work in every
environment, consistent with the other I/O functions. In the browser, use a
`MemoryStore` for an in-place upgrade, or pass `output`.

### High Content Screening (HCS)

Reading and writing HCS plates is not supported yet in the TypeScript package:
`fromHcsZarr` and `toHcsZarr` throw. Use the Python package's `from_hcs_zarr`
and `to_hcs_zarr`. The `HCSPlate`, `HCSWell` and plate metadata types and
schemas are available for plate metadata you read yourself.

## 🆚 Comparison with Python

The TypeScript API closely mirrors the Python interface:

| Python | TypeScript |
|--------|-----------|
| `from_ome_zarr()` | `fromOmeZarr()` |
| `to_ome_zarr()` | `toOmeZarr()` |
| `to_multiscales()` | `toMultiscales()` |
| `to_ngff_image()` | `createNgffImage()` |
| `NgffImage` dataclass | `NgffImage` interface |
| `NgffMultiscales` dataclass | `NgffMultiscales` interface |
| `dask.array.Array` | `DaskArray` (metadata) |
| JSON Schema validation | JSON Schema validation |

### Key Differences

1. **Naming conventions**: Python uses snake_case, TypeScript uses camelCase
2. **Data handling**: Python uses Dask arrays, TypeScript uses array metadata
3. **Async**: TypeScript I/O operations are async by default

## 🐛 Troubleshooting

### Browser CORS Issues

When accessing remote OME-Zarr files in the browser, ensure CORS headers are set:

```typescript
// This may fail due to CORS
const ms = await fromOmeZarr("https://example.com/data.ome.zarr");

// Solution: Ensure server sends proper CORS headers
// Access-Control-Allow-Origin: *
```

### File System Access in Browser

Browsers cannot access local filesystem:

```typescript
// ❌ Won't work in browser
const ms = await fromOmeZarr("/path/to/local/file.ome.zarr");

// ✅ Use HTTP URLs instead
const ms = await fromOmeZarr("http://localhost:8000/file.ome.zarr");
```

### Memory Management

For large datasets, zarrita handles lazy loading automatically:

```typescript
// Data is loaded lazily - metadata read immediately
const multiscales = await fromOmeZarr("large_file.ome.zarr");

// Actual array data loaded on access
const shape = multiscales.images[0].data.shape; // Fast
// Actual data retrieval would happen when reading chunks
```

## 📖 Related Documentation

- [Python Interface](./python.md) - Python API documentation
- [Installation](./installation.md) - Installation and setup guide
- [Methods](./methods.md) - Downsampling methods
- [HCS Support](./hcs.md) - High Content Screening
- [FAQ](./faq.md) - Frequently asked questions

## 📚 External Resources

- [OME-Zarr Specification](https://ngff.openmicroscopy.org/)
- [Zarrita Documentation](https://github.com/manzt/zarrita.js)
- [ITK-Wasm](https://wasm.itk.org/)

## 🤝 Contributing

Contributions are welcome! See the [development documentation](./development.md) for details on:

- Setting up the development environment
- Running tests
- Building the npm package
- Browser testing with Playwright

[Hugging Face Hub]: https://huggingface.co
[Storage Buckets]: https://huggingface.co/docs/hub/storage-buckets
[fine-grained token]: https://huggingface.co/docs/hub/security-tokens
[limits the requests]: https://huggingface.co/docs/hub/rate-limits
[report]: https://github.com/fideus-labs/ngff-zarr/issues
