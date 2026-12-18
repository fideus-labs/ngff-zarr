// SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC
// SPDX-License-Identifier: MIT

/**
 * A stand-in for the Hugging Face Hub and its CDN, as the `fetch` of
 * `HfStoreOptions`.
 *
 * It holds one repository or bucket, its files in a `Map` keyed like a
 * zarrita store (`/zarr.json`), and answers as the Hub was seen to on
 * 2026-12-17: `resolve` of a file kept in git ends on the same origin, that
 * of any other file on a signed CDN URL, which is then read directly. A
 * response is what `fetch` returns after it followed the redirects, so one
 * call here is one request to the origin it was sent to.
 */

export const ENDPOINT = "https://huggingface.co";
export const CDN = "https://us.aws.cdn.hf.co";
export const COMMIT = "0123456789abcdef0123456789abcdef01234567";

export interface HubCall {
  url: string;
  /** Which service the request was sent to. */
  kind: "resolver" | "api" | "cdn" | "other";
  method: string;
  range: string | null;
  authorization: string | null;
  credentials: RequestCredentials | undefined;
}

/**
 * A `Response` as `fetch` returns it after following redirects. `url` and
 * `redirected` are read-only on a constructed `Response`, so they are
 * defined on the instance.
 */
export function hubResponse(
  status: number,
  init: {
    url: string;
    redirected?: boolean;
    headers?: Record<string, string>;
    body?: Uint8Array<ArrayBuffer> | string | null;
  },
): Response {
  const response = new Response(init.body ?? null, {
    status,
    headers: init.headers ?? {},
  });
  Object.defineProperty(response, "url", { value: init.url });
  Object.defineProperty(response, "redirected", {
    value: init.redirected ?? false,
  });
  return response;
}

export interface FakeHubOptions {
  /** `<type>s/<namespace>/<name>` (default `datasets/org/repo`). */
  repo?: string;
  /** The files, by store key. */
  files?: Map<string, Uint8Array>;
  /** Branches and tags, each at {@link COMMIT} (default `main`). */
  revisions?: string[];
}

export class FakeHub {
  readonly calls: HubCall[] = [];
  readonly files: Map<string, Uint8Array>;
  /**
   * Answers a call instead of the Hub when it returns a response. Called
   * after the call is recorded.
   */
  intercept:
    | ((call: HubCall) => Response | undefined | Promise<Response | undefined>)
    | undefined;
  /** Seconds a signed URL is valid for; `undefined` leaves `Expires` out. */
  signedUrlSeconds: number | undefined = 3600;
  /** Seconds the client's clock runs ahead of the Hub's (behind if < 0). */
  clockSkewSeconds = 0;
  private readonly repo: string;
  private readonly revisions: string[];
  private readonly signatures = new Set<string>();
  private signed = 0;

  constructor(options: FakeHubOptions = {}) {
    this.repo = options.repo ?? "datasets/org/repo";
    this.files = options.files ?? new Map();
    this.revisions = [COMMIT, ...(options.revisions ?? ["main"])];
  }

  /** The `fetch` to hand to `createHfStore`. */
  readonly fetch: typeof fetch = async (input, init = {}) => {
    const url = new URL(
      typeof input === "string" || input instanceof URL ? input : input.url,
    );
    const headers = new Headers(init.headers);
    const call: HubCall = {
      url: url.href,
      kind:
        url.origin === CDN
          ? "cdn"
          : url.origin !== ENDPOINT
            ? "other"
            : url.pathname.startsWith("/api/")
              ? "api"
              : "resolver",
      method: init.method ?? "GET",
      range: headers.get("Range"),
      authorization: headers.get("Authorization"),
      credentials: init.credentials,
    };
    this.calls.push(call);
    init.signal?.throwIfAborted();
    const intercepted = await this.intercept?.(call);
    if (intercepted !== undefined) {
      return intercepted;
    }
    if (call.kind === "cdn") {
      return this.cdn(url, call);
    }
    return call.kind === "api" ? this.api(url) : this.resolve(url, call);
  };

  /** The calls sent to one service. */
  sent(kind: HubCall["kind"]): HubCall[] {
    return this.calls.filter((call) => call.kind === kind);
  }

  /** Make the CDN refuse every signed URL handed out so far. */
  revokeSignedUrls(): void {
    this.signatures.clear();
  }

  /** The time by the Hub's clock, in milliseconds. */
  private get now(): number {
    return Date.now() - this.clockSkewSeconds * 1000;
  }

  private get isBucket(): boolean {
    return this.repo.startsWith("buckets/");
  }

  private unauthorized(url: URL): Response {
    return hubResponse(401, {
      url: url.href,
      headers: { "X-Error-Message": "Invalid username or password." },
    });
  }

  private revisionNotFound(url: URL, revision: string): Response {
    return hubResponse(404, {
      url: url.href,
      headers: {
        "X-Error-Code": "RevisionNotFound",
        "X-Error-Message": `Invalid rev id: ${revision}`,
      },
    });
  }

  private api(url: URL): Response {
    const prefix = `/api/${this.repo}/revision/`;
    if (this.isBucket || !url.pathname.startsWith(prefix)) {
      return this.unauthorized(url);
    }
    const revision = decodeURIComponent(url.pathname.slice(prefix.length));
    if (!this.revisions.includes(revision)) {
      return this.revisionNotFound(url, revision);
    }
    return hubResponse(200, {
      url: url.href,
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id: this.repo, sha: COMMIT }),
    });
  }

  private resolve(url: URL, call: HubCall): Response {
    const prefix = `/${this.repo.replace(/^models\//, "")}/resolve/`;
    if (!url.pathname.startsWith(prefix)) {
      return this.unauthorized(url);
    }
    const segments = url.pathname
      .slice(prefix.length)
      .split("/")
      .map(decodeURIComponent);
    if (!this.isBucket) {
      const revision = segments.shift() ?? "";
      if (!this.revisions.includes(revision)) {
        return this.revisionNotFound(url, revision);
      }
    }
    const key = `/${segments.join("/")}`;
    const bytes = this.files.get(key);
    if (bytes === undefined) {
      return hubResponse(404, {
        url: url.href,
        headers: {
          "X-Error-Code": "EntryNotFound",
          "X-Error-Message": "Entry not found",
        },
        body: call.method === "HEAD" ? null : "Entry not found",
      });
    }
    if (key.endsWith(".json")) {
      // Kept in git: a 307 to the resolve cache, on the same origin.
      return serve(bytes, call, `${ENDPOINT}/api/resolve-cache${key}`, true);
    }
    const signature = String(++this.signed);
    this.signatures.add(signature);
    const expires =
      this.signedUrlSeconds === undefined
        ? ""
        : `Expires=${Math.floor(this.now / 1000) + this.signedUrlSeconds}&`;
    return serve(
      bytes,
      call,
      `${CDN}/xet${segments.map((s) => `/${encodeURIComponent(s)}`).join("")}?${expires}Signature=${signature}`,
      true,
    );
  }

  private cdn(url: URL, call: HubCall): Response {
    const expires = url.searchParams.get("Expires");
    if (
      !this.signatures.has(url.searchParams.get("Signature") ?? "") ||
      (expires !== null && Number(expires) * 1000 <= this.now)
    ) {
      return hubResponse(403, { url: url.href });
    }
    const bytes = this.files.get(
      decodeURIComponent(url.pathname.slice("/xet".length)),
    );
    return bytes === undefined
      ? hubResponse(404, {
          url: url.href,
          body: call.method === "HEAD" ? null : "<Error>NoSuchKey</Error>",
        })
      : serve(bytes, call, url.href, false);
  }
}

/** The file, its length for a `HEAD`, or the range asked for. */
function serve(
  bytes: Uint8Array,
  call: HubCall,
  url: string,
  redirected: boolean,
): Response {
  if (call.method === "HEAD") {
    return hubResponse(200, {
      url,
      redirected,
      headers: { "Content-Length": String(bytes.length) },
    });
  }
  const range = /^bytes=(\d+)-(\d+)$/.exec(call.range ?? "");
  if (range === null) {
    return hubResponse(200, { url, redirected, body: bytes.slice() });
  }
  const [start, end] = [Number(range[1]), Number(range[2])];
  return hubResponse(206, {
    url,
    redirected,
    headers: { "Content-Range": `bytes ${start}-${end}/${bytes.length}` },
    body: bytes.slice(start, end + 1),
  });
}
