// SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC
// SPDX-License-Identifier: MIT
/**
 * Read-only access to OME-Zarr stores on the Hugging Face Hub: model, dataset
 * and Space repositories, and Storage Buckets.
 *
 * {@link createHfStore} returns zarrita's `FetchStore` over the Hub's
 * `resolve` route. Its `fetch` handler sends the token to the Hub alone,
 * remembers the signed CDN URL each file redirects to, so the reads of one
 * shard cost one call to the rate-limited resolver, waits out rate limits,
 * and raises {@link HfHubError} where a plain `FetchStore` would read a
 * refused request as a missing chunk. No Node.js dependency.
 */
import * as zarr from "zarrita";

/** The kind of place on the Hub a location names. */
export type HfRepoType = "model" | "dataset" | "space" | "bucket";

/** A location on the Hub, as {@link parseHfLocation} reads it. */
export interface HfLocation {
  repoType: HfRepoType;
  /** `<namespace>/<name>` of the repository or bucket. */
  repoId: string;
  /**
   * Branch, tag, commit or special ref (`refs/pr/N`, `refs/convert/<name>`),
   * decoded. Absent when the input names none; a bucket takes none.
   */
  revision?: string;
  /** Path below the root of the repository or bucket; `""` for the root. */
  path: string;
}

/** What tells a URL of the Hub from any other. */
export interface HfLocationOptions {
  /**
   * The Hub to read from, an http(s) URL (default `https://huggingface.co`).
   * With an `http:` endpoint, a `token` travels in clear text: use one only
   * on loopback or a trusted network.
   */
  endpoint?: string;
}

export interface HfStoreOptions extends HfLocationOptions {
  /**
   * An access token, or a function that returns one, called for every
   * request to the Hub. Only a private or gated repository needs it. It is
   * sent to the endpoint alone, never to the CDN the Hub redirects to.
   * The store keeps the signed CDN URLs of files it has read until they
   * expire (about an hour), and reads those files again without the token:
   * after a logout or a change of token, open a new store.
   */
  token?: string | (() => string | undefined | Promise<string | undefined>);
  /** The revision to read; overrides the location's own (default `main`). */
  revision?: string;
  /**
   * Resolve the revision to its commit once, and read every file at that
   * commit, so a push during the read cannot mix two versions (default
   * `true`). See {@link HfStore.hfCommit}.
   */
  pinRevision?: boolean;
  /** How often a request the Hub answers with 429 or 5xx is sent again (default 3). */
  maxRetries?: number;
  /**
   * How many files are remembered with their signed CDN URL, or as served by
   * the Hub without one, least recently used first out (default 10 000).
   */
  maxSignedUrls?: number;
  /**
   * Called before each wait for a rate limit to reset: `resetSeconds` as the
   * Hub reports it, `attempt` counted from 1.
   */
  onRateLimit?: (info: { resetSeconds: number; attempt: number }) => void;
  /**
   * The `fetch` to send requests with (default: the global one). The Hub
   * redirects the first read of a file to its CDN, and `fetch` follows the
   * redirect: it must drop `Authorization` when the redirect leads to
   * another origin, as the Fetch standard asks and browsers and Node.js do,
   * or the token reaches the CDN.
   */
  fetch?: typeof fetch;
}

/**
 * The Hub refused a request: the repository is private or gated, the
 * revision does not exist, or the Hub failed. Never read as a missing chunk.
 */
export class HfHubError extends Error {
  /** The HTTP status of the response. */
  readonly status: number;
  /** The Hub's `X-Error-Code`, such as `GatedRepo` or `RevisionNotFound`. */
  readonly code: string | undefined;
  /** The URL of the Hub the request was for; never a signed CDN URL. */
  readonly url: string;

  constructor(init: {
    status: number;
    code?: string | undefined;
    message: string;
    url: string;
  }) {
    super(init.message);
    this.name = "HfHubError";
    this.status = init.status;
    this.code = init.code;
    this.url = init.url;
  }
}

/**
 * The Hub still answered 429 after the last retry, or reported a reset more
 * than 15 minutes away, which is not waited for.
 */
export class HfRateLimitError extends HfHubError {
  /** Seconds until the limit resets, when the Hub reported them. */
  readonly resetSeconds: number | undefined;

  constructor(init: {
    code?: string | undefined;
    message: string;
    url: string;
    resetSeconds: number | undefined;
  }) {
    super({ ...init, status: 429 });
    this.name = "HfRateLimitError";
    this.resetSeconds = init.resetSeconds;
  }
}

const HF_PROTOCOL = "hf://";
const DEFAULT_ENDPOINT = "https://huggingface.co";
const GRAMMAR = "hf://[<type>/]<namespace>/<name>[@<revision>][/<path>]";

/** The plural a location spells each type with. */
const TYPE_OF_PREFIX = new Map<string, HfRepoType>([
  ["models", "model"],
  ["datasets", "dataset"],
  ["spaces", "space"],
  ["buckets", "bucket"],
]);
const SINGULAR_PREFIXES = ["model", "dataset", "space", "bucket", "kernel"];
/** Routes of the Hub that are no repository owner. */
const UNSUPPORTED_NAMESPACES = ["papers", "collections", "docs"];
/** Routes of a repository URL that are followed by `<revision>/<path>`. */
const REPO_ROUTES = ["blame", "blob", "raw", "resolve", "tree"];
/** Routes of a bucket URL, followed by `<path>`: a bucket has no revision. */
const BUCKET_ROUTES = ["resolve", "tree"];
/** Revisions that contain a `/`, read whole rather than cut at it. */
const SPECIAL_REF = /^refs\/(?:convert\/[\w.-]+|pr\/\d+)(?=\/|$)/;
const REPO_ID_PART = /^\w(?:[\w.-]{0,94}\w)?$/;
const COMMIT = /^[0-9a-f]{40}$/i;

/** Signed URLs are dropped this long before they expire. */
const EXPIRY_MARGIN_MS = 60_000;
/**
 * How long a signed URL is kept at least, and one without an `Expires`
 * parameter: the CDN has just served it, whatever the local clock says.
 */
const DEFAULT_TTL_MS = 300_000;
const BACKOFF_MS = 500;
/**
 * The longest wait before a retry: three of the Hub's five-minute rate-limit
 * windows. A rate limit that resets later throws at once.
 */
const MAX_WAIT_MS = 900_000;

/** Whether a response is waited out and sent again: a 429 or a 5xx. */
function isRetriable(status: number): boolean {
  return status === 429 || status >= 500;
}

/**
 * Whether the resolver's answer to one read of a file is the answer to every
 * read of it, whatever its method or range: a 429 or 5xx to wait out, a
 * refusal (401, 403) or a missing file (404). Not a 416, which is about the
 * range asked for.
 */
function answersEveryRead(status: number): boolean {
  return isRetriable(status) || [401, 403, 404].includes(status);
}

function invalid(input: string, reason: string): Error {
  return new Error(`Invalid Hugging Face location '${input}': ${reason}`);
}

/**
 * The origin of the Hub at `endpoint`, and the URL its routes are below;
 * refused unless an http(s) URL.
 */
function endpointOf(endpoint: string | undefined): {
  origin: string;
  host: string;
  prefix: string;
} {
  let url: URL | undefined;
  try {
    url = new URL(endpoint ?? DEFAULT_ENDPOINT);
  } catch {
    url = undefined;
  }
  // `localhost:8080` parses, as a URL of the scheme `localhost:`.
  if (url === undefined || !["http:", "https:"].includes(url.protocol)) {
    throw new Error(
      `Invalid Hugging Face endpoint '${endpoint}': expected an http(s) URL.`,
    );
  }
  return {
    origin: url.origin,
    host: url.host,
    prefix: url.pathname.replace(/\/+$/, ""),
  };
}

/** Whether `url` is on the endpoint's host, below its path prefix. */
function isBelowEndpoint(
  url: URL,
  endpoint: { host: string; prefix: string },
): boolean {
  return (
    url.host === endpoint.host &&
    `${url.pathname}/`.startsWith(`${endpoint.prefix}/`)
  );
}

/** `input` as a URL of the Hub, or `undefined` when it is not one. */
function hubUrl(input: string, endpoint: string | undefined): URL | undefined {
  if (!/^https?:\/\//i.test(input)) {
    return undefined;
  }
  let url: URL;
  try {
    url = new URL(input);
  } catch {
    return undefined;
  }
  // An endpoint below a path prefix shares its host with whatever else it
  // serves: only the URLs below the prefix are the Hub's.
  const below = isBelowEndpoint(url, endpointOf(endpoint));
  return below || url.host === new URL(DEFAULT_ENDPOINT).host ? url : undefined;
}

/**
 * Whether `input` names a location on the Hugging Face Hub: an `hf://` URI,
 * or an `http(s)` URL on `huggingface.co` or below `options.endpoint`.
 * {@link parseHfLocation} may still refuse it.
 *
 * @throws when `input` is an http(s) URL and `options.endpoint` is not one.
 */
export function isHfLocation(
  input: unknown,
  options: HfLocationOptions = {},
): boolean {
  return (
    typeof input === "string" &&
    (input.startsWith(HF_PROTOCOL) ||
      hubUrl(input, options.endpoint) !== undefined)
  );
}

/** Refuse a route of the Hub that only looks like a repository owner. */
function checkOwner(input: string, owner: string): void {
  if (UNSUPPORTED_NAMESPACES.includes(owner)) {
    throw invalid(input, `'${owner}/' is not a repository or a bucket.`);
  }
}

/** One URL path segment, decoded; left as it is when it does not decode. */
function decodeSegment(segment: string): string {
  try {
    return decodeURIComponent(segment);
  } catch {
    return segment;
  }
}

/** The part of an `hf://` URI after the protocol that `url` stands for. */
function uriBodyOfUrl(
  input: string,
  url: URL,
  endpoint: string | undefined,
): string {
  const hub = endpointOf(endpoint);
  let { pathname } = url;
  if (isBelowEndpoint(url, hub)) {
    pathname = pathname.slice(hub.prefix.length);
  }
  // The `/` that starts the path and those that end a folder are read past;
  // an empty segment between is refused, as `checkedPath` refuses it in a URI.
  const trimmed = pathname.replace(/^\//, "").replace(/\/+$/, "");
  let segments = trimmed === "" ? [] : trimmed.split("/");
  if (segments.includes("")) {
    throw invalid(input, `the URL path '${pathname}' has an empty segment.`);
  }
  let type = "";
  if (TYPE_OF_PREFIX.has(segments[0]) || segments[0] === "kernels") {
    type = `${segments[0]}/`;
    segments = segments.slice(1);
  }
  checkOwner(input, segments[0]);
  if (segments.length < 2) {
    throw invalid(
      input,
      "the URL names no <namespace>/<name> repository or bucket.",
    );
  }
  const [namespace, name, route, ...rest] = segments;
  // No repository or bucket id holds an `@`; in the URI it would start the
  // revision, and `repo@v1/resolve/main` would read as the revision `v1@main`.
  if (`${namespace}/${name}`.includes("@")) {
    throw invalid(
      input,
      `'${namespace}/${name}' is not a <namespace>/<name> repository or ` +
        "bucket id.",
    );
  }
  const id = `${type}${namespace}/${name}`;
  if (route === undefined) {
    return id;
  }
  const routes = type === "buckets/" ? BUCKET_ROUTES : REPO_ROUTES;
  if (!routes.includes(route)) {
    throw invalid(
      input,
      `the '/${route}/' route names no file or folder; use one of ` +
        `${routes.map((known) => `'/${known}/'`).join(", ")}.`,
    );
  }
  if (rest.length === 0) {
    return id;
  }
  // Each segment is decoded once; a decoded `/` in the path is a step, as
  // the Hub reads it.
  if (type === "buckets/") {
    return `${id}/${rest.map(decodeSegment).join("/")}`;
  }
  // The revision is one segment (`feature%2Ffoo`) or a special ref. It is
  // encoded again for the URI, which decodes it.
  const count = SPECIAL_REF.exec(rest.join("/"))?.[0].split("/").length ?? 1;
  const revision = rest.slice(0, count).map(decodeSegment).join("/");
  const path = rest.slice(count).map(decodeSegment).join("/");
  return `${id}@${encodeURIComponent(revision)}${path === "" ? "" : `/${path}`}`;
}

/** `path`, refused when a segment is empty, `.` or `..`. */
function checkedPath(input: string, path: string): string {
  if (
    path !== "" &&
    path.split("/").some((segment) => ["", ".", ".."].includes(segment))
  ) {
    throw invalid(
      input,
      `the path '${path}' has an empty, '.' or '..' segment.`,
    );
  }
  return path;
}

/**
 * Read an `hf://` URI or a URL of the Hub.
 *
 * The URI grammar is that of `huggingface_hub`:
 * `hf://[<type>/]<namespace>/<name>[@<revision>][/<path>]`, with the types
 * `models/` (the default), `datasets/`, `spaces/` and `buckets/`. A revision
 * is one segment (`feature%2Ffoo` for a name with a `/`), or a special ref
 * such as `refs/pr/3`. Of a URL, the repository or bucket page and the
 * `resolve`, `tree`, `blob`, `raw` and `blame` routes are read, on
 * `huggingface.co` or below `options.endpoint`; its query and fragment
 * are dropped. Anything else throws.
 *
 * @see https://huggingface.co/docs/huggingface_hub/en/package_reference/hf_uris
 */
export function parseHfLocation(
  input: string,
  options: HfLocationOptions = {},
): HfLocation {
  let body: string;
  if (input.startsWith(HF_PROTOCOL)) {
    body = input.slice(HF_PROTOCOL.length);
  } else {
    const url = hubUrl(input, options.endpoint);
    if (url === undefined) {
      throw invalid(input, `expected ${GRAMMAR} or a URL of the Hub.`);
    }
    body = uriBodyOfUrl(input, url, options.endpoint);
  }

  const slash = body.indexOf("/");
  const first = slash === -1 ? body : body.slice(0, slash);
  let repoType: HfRepoType = "model";
  if (TYPE_OF_PREFIX.has(first)) {
    repoType = TYPE_OF_PREFIX.get(first)!;
    body = slash === -1 ? "" : body.slice(slash + 1);
  } else if (first === "kernels") {
    throw invalid(input, "kernel repositories are not supported.");
  } else if (SINGULAR_PREFIXES.includes(first)) {
    throw invalid(input, `the type prefix is plural: '${first}s/'.`);
  }
  // An empty segment after `hf://` or the type: read past, it would let
  // `hf:///datasets/org/repo` name the model `datasets/org`.
  if (body.startsWith("/")) {
    throw invalid(input, "an empty segment comes before <namespace>/<name>.");
  }
  const location = body.replace(/\/+$/, "");
  if (location === "") {
    throw invalid(input, `no <namespace>/<name> follows; expected ${GRAMMAR}.`);
  }
  checkOwner(input, location.split("/", 1)[0]);

  if (repoType === "bucket") {
    const [namespace = "", name = "", ...rest] = location.split("/");
    if (namespace === "" || name === "") {
      throw invalid(input, "a bucket is named <namespace>/<name>.");
    }
    if (namespace.includes("@") || name.includes("@")) {
      throw invalid(input, "a bucket takes no revision.");
    }
    // `fetch` would read them as path steps, out of the bucket's route.
    if ([namespace, name].some((part) => part === "." || part === "..")) {
      throw invalid(
        input,
        `'${namespace}/${name}' is not a <namespace>/<name> bucket id.`,
      );
    }
    return {
      repoType,
      repoId: `${namespace}/${name}`,
      path: checkedPath(input, rest.join("/")),
    };
  }

  // An `@` right after `<namespace>/<name>` starts the revision; one further
  // on is part of a file name.
  const at = location.indexOf("@");
  let repoId: string;
  let revision: string | undefined;
  let path: string;
  if (at === -1 || location.slice(0, at).split("/").length > 2) {
    const [namespace, name, ...rest] = location.split("/");
    repoId = name === undefined ? namespace : `${namespace}/${name}`;
    path = rest.join("/");
  } else {
    repoId = location.slice(0, at);
    const after = location.slice(at + 1);
    const special = SPECIAL_REF.exec(after)?.[0];
    const cut = special?.length ?? after.indexOf("/");
    const encoded = cut === -1 ? after : after.slice(0, cut);
    try {
      revision = decodeURIComponent(encoded);
    } catch {
      throw invalid(input, `the revision '${encoded}' is not URL-encoded.`);
    }
    if (revision === "") {
      throw invalid(input, "the revision after '@' is empty.");
    }
    path = cut === -1 ? "" : after.slice(cut + 1);
  }
  const parts = repoId.split("/");
  if (
    parts.length !== 2 ||
    !parts.every((part) => REPO_ID_PART.test(part)) ||
    /--|\.\./.test(repoId) ||
    repoId.endsWith(".git")
  ) {
    throw invalid(
      input,
      `'${repoId}' is not a <namespace>/<name> repository id` +
        (parts.length === 1 && parts[0] !== ""
          ? ": a repository without a namespace is not supported."
          : "."),
    );
  }
  return {
    repoType,
    repoId,
    ...(revision !== undefined && { revision }),
    path: checkedPath(input, path),
  };
}

/** The `resolve` URL of `location`, at `revision` unless it is a bucket. */
function resolveUrl(
  base: string,
  location: HfLocation,
  revision: string | undefined,
): string {
  const segments = [
    ...(location.repoType === "model" ? [] : [`${location.repoType}s`]),
    ...location.repoId.split("/"),
    "resolve",
    ...(revision === undefined ? [] : [revision]),
    ...(location.path === "" ? [] : location.path.split("/")),
  ];
  return `${base}/${segments.map(encodeURIComponent).join("/")}`;
}

/**
 * A `FetchStore` over a location on the Hugging Face Hub. Create one with
 * {@link createHfStore}.
 */
export class HfStore extends zarr.FetchStore {
  /** The location read, with the revision asked for (`main` by default). */
  readonly hfLocation: HfLocation;
  /**
   * The commit every file is read at: the one the revision named when the
   * store was created, or the revision itself when it is a commit. `undefined`
   * for a bucket, with `pinRevision: false`, and when the Hub could not be
   * asked; the files are then read at the revision as it moves.
   */
  readonly hfCommit: string | undefined;

  /** @internal */
  constructor(
    url: string,
    handler: (request: Request) => Promise<Response>,
    location: HfLocation,
    commit: string | undefined,
  ) {
    super(url, { fetch: handler });
    this.hfLocation = location;
    this.hfCommit = commit;
  }

  /** The location as a canonical `hf://` URI. */
  override toString(): string {
    const { repoType, repoId, revision, path } = this.hfLocation;
    const at =
      revision === undefined
        ? ""
        : `@${SPECIAL_REF.exec(revision)?.[0] === revision ? revision : encodeURIComponent(revision)}`;
    return `${HF_PROTOCOL}${repoType}s/${repoId}${at}${path === "" ? "" : `/${path}`}`;
  }
}

/** `value`, or `fallback` when absent; refused unless a whole number ≥ 0. */
function countOption(
  name: string,
  value: number | undefined,
  fallback: number,
): number {
  if (value === undefined) {
    return fallback;
  }
  if (!Number.isSafeInteger(value) || value < 0) {
    throw new RangeError(
      `HfStoreOptions.${name} must be a whole number of 0 or more, not ${value}.`,
    );
  }
  return value;
}

/** Resolve after `ms`, or reject with the signal's reason once it aborts. */
function sleep(ms: number, signal: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal.aborted) {
      reject(signal.reason);
      return;
    }
    const abort = () => {
      clearTimeout(timer);
      reject(signal.reason);
    };
    const timer = setTimeout(() => {
      signal.removeEventListener("abort", abort);
      resolve();
    }, ms);
    signal.addEventListener("abort", abort, { once: true });
  });
}

/** `promise`, or a rejection with the signal's reason once it aborts. */
function untilAborted<T>(promise: Promise<T>, signal: AbortSignal): Promise<T> {
  return new Promise((resolve, reject) => {
    if (signal.aborted) {
      reject(signal.reason);
      return;
    }
    const abort = () => reject(signal.reason);
    signal.addEventListener("abort", abort, { once: true });
    promise
      .then(resolve, reject)
      .finally(() => signal.removeEventListener("abort", abort));
  });
}

/**
 * The length of the file `response` is for: the total of `Content-Range`,
 * else the `Content-Length` of a whole, unencoded file; `undefined` when
 * neither is to be seen.
 */
function lengthOf(response: Response): number | undefined {
  const { headers, status } = response;
  const total = /\/(\d+)\s*$/.exec(headers.get("Content-Range") ?? "")?.[1];
  if (total !== undefined) {
    return Number(total);
  }
  const length = headers.get("Content-Length")?.trim() ?? "";
  return status === 200 &&
    !headers.has("Content-Encoding") &&
    /^\d+$/.test(length)
    ? Number(length)
    : undefined;
}

/**
 * The bytes `range` asks for, of a 200 that sent the whole file instead: as
 * HTTP lets a server do, and `FetchStore` would return all of it.
 */
async function rangeOf(response: Response, range: string): Promise<Response> {
  const bytes = new Uint8Array(await response.arrayBuffer());
  const match = /^bytes=(\d*)-(\d*)$/.exec(range.trim());
  if (match === null || match[1] + match[2] === "") {
    throw new Error(`Cannot read the range '${range}' of a whole file.`);
  }
  const [start, end] =
    match[1] === ""
      ? [Math.max(0, bytes.length - Number(match[2])), bytes.length]
      : [
          Number(match[1]),
          match[2] === "" ? bytes.length : Number(match[2]) + 1,
        ];
  if (start >= bytes.length || end <= start) {
    throw new Error(
      `The range '${range}' is past the end of the file, ${bytes.length} bytes.`,
    );
  }
  const part = bytes.slice(start, Math.min(end, bytes.length));
  return new Response(part, {
    status: 206,
    headers: {
      "Content-Range": `bytes ${start}-${start + part.length - 1}/${bytes.length}`,
    },
  });
}

/** Release the connection of a response whose body is not read. */
async function discard(response: Response): Promise<void> {
  try {
    await response.body?.cancel();
  } catch {
    // Nothing to release.
  }
}

/** Seconds until a 429's limit resets: `t=` of `RateLimit`, or `Retry-After`. */
function resetSecondsOf(headers: Headers): number | undefined {
  const window = /(?:^|;)\s*t=(\d+)/.exec(headers.get("RateLimit") ?? "")?.[1];
  if (window !== undefined) {
    return Number(window);
  }
  const retryAfter = headers.get("Retry-After")?.trim() ?? "";
  if (/^\d+$/.test(retryAfter)) {
    return Number(retryAfter);
  }
  const date = Date.parse(retryAfter);
  return Number.isNaN(date)
    ? undefined
    : Math.max(0, Math.ceil((date - Date.now()) / 1000));
}

/** The error for a response the Hub (or, `fromHub` false, its CDN) refused. */
function hubError(
  response: Response,
  url: string,
  fromHub: boolean,
  retries = 0,
): HfHubError {
  const { status } = response;
  const code = response.headers.get("X-Error-Code") ?? undefined;
  const said = response.headers.get("X-Error-Message");
  const resetSeconds =
    status === 429 ? resetSecondsOf(response.headers) : undefined;
  let reason: string;
  if (!fromHub && (status === 401 || status === 403)) {
    reason = "the signed download URL was refused";
  } else if (!fromHub && status === 429) {
    // The CDN's limit is not the resolvers' one a token raises.
    reason = "the CDN's rate limit was reached";
  } else if (!fromHub && status >= 500) {
    reason = "the CDN failed";
  } else if (!fromHub) {
    // Such as a 416 for a range past the end of a truncated file.
    reason = "unexpected response from the CDN";
  } else if (status === 429) {
    reason =
      "rate limit reached; a token raises it, and a sharded store needs " +
      "fewer requests";
  } else if (status >= 500) {
    reason = "the Hub failed";
  } else if (status === 401) {
    reason =
      "gated or private, or it does not exist: pass a token that may read " +
      "it as `hf.token`";
  } else if (status === 403) {
    reason =
      "access denied: the token may not read it, or access to a gated " +
      "repository was not granted";
  } else if (code === "RevisionNotFound") {
    reason =
      "revision not found: check the branch, tag or commit, and write a " +
      "'/' in its name as '%2F'";
  } else if (status === 404) {
    reason = "repository or bucket not found";
  } else {
    reason = "unexpected response";
  }
  const message =
    `Hugging Face answered ${status}${code === undefined ? "" : ` ${code}`} ` +
    `for ${url}${retries > 0 ? ` after ${retries} retries` : ""}: ${reason}.` +
    (resetSeconds === undefined
      ? ""
      : ` The limit resets in ${resetSeconds} s.`) +
    (said === null ? "" : ` The Hub says: ${said}`);
  return status === 429
    ? new HfRateLimitError({ code, message, url, resetSeconds })
    : new HfHubError({ status, code, message, url });
}

/**
 * Open a location on the Hugging Face Hub as a read-only store.
 *
 * `input` is an `hf://` URI or a pasted URL of the Hub (see
 * {@link parseHfLocation}); `fromOmeZarr` calls this for such a string, with
 * its `hf` option. Unless `pinRevision` is `false`, the revision is resolved
 * to its commit first, with one request to the Hub's API.
 *
 * Buckets are read the same way, without a revision or a pinned commit.
 *
 * @throws {HfHubError} when the Hub refuses the revision lookup, or later a
 *   read: 401, 403, a 404 other than a missing file, 5xx after the retries.
 * @throws {HfRateLimitError} when the Hub still answers 429 after the retries.
 */
export async function createHfStore(
  input: string,
  options: HfStoreOptions = {},
): Promise<HfStore> {
  const parsed = parseHfLocation(input, options);
  if (parsed.repoType === "bucket" && options.revision !== undefined) {
    throw invalid(input, "a bucket takes no revision.");
  }
  const location: HfLocation =
    parsed.repoType === "bucket"
      ? parsed
      : { ...parsed, revision: options.revision ?? parsed.revision ?? "main" };
  // Its segment would be left out of every URL, and the store would hold
  // every revision below the resolve route.
  if (location.revision === "") {
    throw invalid(input, "the revision is empty.");
  }
  // `fetch` would read them as path steps, and so ask another route.
  if (location.revision === "." || location.revision === "..") {
    throw invalid(input, "'.' and '..' are not revisions.");
  }
  const endpoint = endpointOf(options.endpoint);
  const base = endpoint.origin + endpoint.prefix;
  const fetchImpl: typeof fetch =
    options.fetch ?? ((url, init) => fetch(url, init));
  const maxRetries = countOption("maxRetries", options.maxRetries, 3);
  const maxSignedUrls = countOption(
    "maxSignedUrls",
    options.maxSignedUrls,
    10_000,
  );

  /**
   * `fetch` of `url` without cookies, and with the token only when `url` is
   * the endpoint's own: a browser would refuse to send `Authorization` to
   * the CDN, and nothing else may see the token.
   */
  const send = async (
    url: string,
    init: {
      method: string;
      headers?: Headers;
      signal?: AbortSignal;
      integrity?: string;
    },
  ): Promise<Response> => {
    const headers = new Headers(init.headers);
    headers.delete("Authorization");
    if (new URL(url).origin === endpoint.origin) {
      // An abort ends the wait for a token function: the read rejects, and
      // releases its resolver entry to the reads waiting for it.
      const token =
        typeof options.token === "function"
          ? await (init.signal
              ? untilAborted(Promise.resolve(options.token()), init.signal)
              : options.token())
          : options.token;
      if (token) {
        headers.set("Authorization", `Bearer ${token}`);
      }
    }
    return await fetchImpl(url, { ...init, headers, credentials: "omit" });
  };

  let commit: string | undefined;
  if (location.revision !== undefined && COMMIT.test(location.revision)) {
    commit = location.revision;
  } else if (location.revision !== undefined && (options.pinRevision ?? true)) {
    const url =
      `${base}/api/${location.repoType}s/` +
      `${location.repoId.split("/").map(encodeURIComponent).join("/")}` +
      `/revision/${encodeURIComponent(location.revision)}?expand%5B%5D=sha`;
    let problem: string;
    try {
      const response = await send(url, { method: "GET" });
      if ([401, 403, 404].includes(response.status)) {
        await discard(response);
        throw hubError(response, url, true);
      }
      let sha: unknown;
      if (response.ok) {
        ({ sha } = (await response.json()) as { sha?: unknown });
      } else {
        await discard(response);
      }
      if (typeof sha === "string" && COMMIT.test(sha)) {
        commit = sha;
      }
      problem = `the Hub answered ${response.status}`;
    } catch (error) {
      if (error instanceof HfHubError) {
        throw error;
      }
      problem = error instanceof Error ? error.message : String(error);
    }
    if (commit === undefined) {
      console.warn(
        `[ngff-zarr] Could not resolve '${location.revision}' of ` +
          `${location.repoId} to a commit (${problem}); reading it unpinned.`,
      );
    }
  }

  /**
   * Signed CDN URLs by resolve URL, the least recently used first; `null` for
   * a file the Hub serves itself, which has none to wait for.
   */
  const signedUrls = new Map<
    string,
    { url: string | null; expiresAt: number; length?: number | undefined }
  >();
  /** A response, and whether the Hub (not its CDN) sent it. */
  type Exchange = { response: Response; fromHub: boolean };
  /**
   * The resolve URLs a request is at the resolver for. Each settles to what
   * those waiting do next: look again (`true`) once a signed URL is
   * remembered or the request threw; ask the resolver themselves (`false`)
   * when the file has none; or, when its answer holds for every read (see
   * `answersEveryRead`), take a body-less copy of it as their own: a 429 or
   * 5xx to wait out rather than ask a failing resolver, a refusal to throw,
   * a missing file to read as missing. A token function may have given a new
   * token since the refused request, so its 401 and 403 are not shared.
   */
  const resolving = new Map<string, Promise<boolean | Exchange>>();

  /** The remembered signed URL of `key`, `null` for none, or `undefined`. */
  const signedUrlOf = (key: string): string | null | undefined => {
    const entry = signedUrls.get(key);
    if (entry === undefined) {
      return undefined;
    }
    signedUrls.delete(key);
    if (entry.expiresAt <= Date.now()) {
      return undefined;
    }
    signedUrls.set(key, entry);
    return entry.url;
  };

  /**
   * Remember the signed URL `response` was redirected to, or that the Hub
   * served the file itself; whether it was a signed URL.
   */
  const remember = (key: string, response: Response): boolean => {
    if (!response.ok || maxSignedUrls < 1) {
      return false;
    }
    let url: string | null = null;
    let expiresAt = Date.now() + DEFAULT_TTL_MS;
    if (response.redirected && response.url !== "") {
      const target = new URL(response.url);
      if (target.origin !== endpoint.origin) {
        url = response.url;
        // Kept a while even when the local clock, running ahead of the
        // CDN's, has it expired already. One running behind keeps it too
        // long, until the CDN refuses it with 403.
        const expires = Number(target.searchParams.get("Expires"));
        if (expires > 0) {
          expiresAt = Math.max(expiresAt, expires * 1000 - EXPIRY_MARGIN_MS);
        }
      }
    }
    signedUrls.delete(key);
    signedUrls.set(key, { url, expiresAt, length: lengthOf(response) });
    if (signedUrls.size > maxSignedUrls) {
      signedUrls.delete(signedUrls.keys().next().value!);
    }
    return url !== null;
  };

  /**
   * One exchange for `request`: with the file's signed URL when one is
   * remembered, else with the resolver, which at most one request per file
   * calls at a time while its signed URL is unknown.
   */
  const exchange = async (request: Request): Promise<Exchange> => {
    const key = request.url;
    /** The length of the file behind the signed URL refused, when known. */
    let measured: number | undefined;
    // The caller's integrity is checked against the bytes that come back,
    // after any redirect: from the CDN, or the Hub for a file kept in git.
    const init = {
      method: request.method,
      headers: request.headers,
      signal: request.signal,
      ...(request.integrity && { integrity: request.integrity }),
    };
    const fromHub = (response: Response, sentTo: string): boolean =>
      new URL(response.url || sentTo).origin === endpoint.origin;
    const viaResolver = async () => {
      const response = await send(key, init);
      return { response, signed: remember(key, response) };
    };
    /** One exchange with the resolver, waiting for no other read's. */
    const alone = async (): Promise<Exchange> => {
      const { response } = await viaResolver();
      return { response, fromHub: fromHub(response, key) };
    };
    /** A refusal by the Hub that a later token, not this one, may lift. */
    const refusedToken = (next: Exchange) =>
      next.fromHub &&
      typeof options.token === "function" &&
      (next.response.status === 401 || next.response.status === 403);
    let refused = false;
    const exchanged = await (async (): Promise<Exchange> => {
      for (;;) {
        const signedUrl = signedUrlOf(key);
        if (signedUrl === null) {
          // The Hub serves the file itself: there is no signed URL to wait for.
          return await alone();
        }
        if (signedUrl !== undefined) {
          let response: Response | undefined;
          try {
            response = await send(signedUrl, init);
          } catch (error) {
            // A browser reports a CDN error without CORS headers, such as a
            // 403, as a network error: read it as a 403, unless aborted.
            if (refused || request.signal.aborted) {
              throw error;
            }
          }
          if (response !== undefined && (response.status !== 403 || refused)) {
            const entry = signedUrls.get(key);
            const length = lengthOf(response);
            if (entry?.url === signedUrl && length !== undefined) {
              entry.length = length;
            }
            return { response, fromHub: fromHub(response, signedUrl) };
          }
          // Expired early or revoked: ask the resolver for a new one, once.
          // Another read may have done so already; keep the URL it got.
          if (response !== undefined) {
            await discard(response);
          }
          const entry = signedUrls.get(key);
          measured = entry?.url === signedUrl ? entry.length : undefined;
          if (entry?.url === signedUrl) {
            signedUrls.delete(key);
          }
          refused = true;
          continue;
        }
        const pending = resolving.get(key);
        if (pending !== undefined) {
          const next = await untilAborted(pending, request.signal);
          if (next === true) {
            continue;
          }
          if (next === false || refusedToken(next)) {
            return await alone();
          }
          return next;
        }
        let settle!: (next: boolean | Exchange) => void;
        resolving.set(
          key,
          new Promise<boolean | Exchange>((resolve) => {
            settle = resolve;
          }),
        );
        let next: boolean | Exchange = true;
        try {
          const { response, signed } = await viaResolver();
          const exchanged = { response, fromHub: fromHub(response, key) };
          next = answersEveryRead(response.status)
            ? {
                response: new Response(null, {
                  status: response.status,
                  headers: response.headers,
                }),
                fromHub: exchanged.fromHub,
              }
            : signed;
          return exchanged;
        } finally {
          resolving.delete(key);
          settle(next);
        }
      }
    })();
    // A range was measured on the file behind the refused URL: its bytes
    // are those of another file when the one the resolver now names has
    // another length, as a file of a bucket or of a branch can.
    const { response } = exchanged;
    if (
      measured === undefined ||
      !response.ok ||
      !request.headers.has("Range")
    ) {
      return exchanged;
    }
    let length = lengthOf(response);
    const entry = signedUrls.get(key);
    if (length === undefined && entry?.url) {
      // A browser hides `Content-Range` from the CDN: ask for the length.
      if (entry.length === undefined) {
        const head = await send(entry.url, {
          method: "HEAD",
          signal: request.signal,
        });
        await discard(head);
        entry.length = head.ok ? lengthOf(head) : undefined;
      }
      length = entry.length;
    }
    if (length === undefined || length === measured) {
      return exchanged;
    }
    await discard(response);
    throw new Error(
      `${key} changed while it was read: it was ${measured} bytes, it is ` +
        `${length} now. Read it again.`,
    );
  };

  const storeUrl = resolveUrl(base, location, commit ?? location.revision);
  /** Where `FetchStore` resolves the store's keys: below `storeUrl`. */
  const below = new URL(storeUrl).href.replace(/\/?$/, "/");

  /**
   * The store's `fetch`: 200 and 206 pass, and so does the 404 of a missing
   * file, which the store reads as a missing chunk. 429 and 5xx are waited
   * out and sent again; whatever else the Hub answers throws. So does a
   * request outside the store, which is not sent.
   */
  const handler = async (request: Request): Promise<Response> => {
    // The URL parser reads `%2e%2e` in a key as `..`, and a key can come
    // from the store's own metadata: it may not take the token elsewhere.
    if (!request.url.startsWith(below)) {
      throw new Error(
        `The key resolves to ${request.url}, outside the store at ` +
          `${storeUrl}; a Hugging Face store reads only its own files.`,
      );
    }
    for (let attempt = 0; ; attempt++) {
      const { response, fromHub } = await exchange(request);
      const { status } = response;
      if (status === 200 && request.headers.has("Range")) {
        return await rangeOf(response, request.headers.get("Range")!);
      }
      if (status === 200 || status === 206) {
        return response;
      }
      if (
        status === 404 &&
        (!fromHub || response.headers.get("X-Error-Code") === "EntryNotFound")
      ) {
        // The store reads no body of a 404: release it here, so a missing
        // chunk does not hold a connection until it is garbage collected.
        await discard(response);
        return new Response(null, { status, headers: response.headers });
      }
      await discard(response);
      if (!isRetriable(status) || attempt >= maxRetries) {
        throw hubError(response, request.url, fromHub, attempt);
      }
      let waitMs = Math.min(BACKOFF_MS * 2 ** attempt, MAX_WAIT_MS);
      if (status === 429) {
        const reported = resetSecondsOf(response.headers);
        if (reported !== undefined && reported * 1000 > MAX_WAIT_MS) {
          // Too long for a read to hang: the error tells when to come back.
          throw hubError(response, request.url, fromHub, attempt);
        }
        const resetSeconds =
          reported ?? Math.min(2 ** attempt, MAX_WAIT_MS / 1000);
        options.onRateLimit?.({ resetSeconds, attempt: attempt + 1 });
        waitMs = Math.max(1, resetSeconds) * 1000;
      }
      await sleep(waitMs, request.signal);
    }
  };

  return new HfStore(storeUrl, handler, location, commit);
}
