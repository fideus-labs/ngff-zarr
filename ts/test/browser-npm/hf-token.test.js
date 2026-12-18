// SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC
// SPDX-License-Identifier: MIT
//
// Where the browser sends the token of a Hugging Face store, without the
// network: a stand-in for the Hub and one for its CDN, on two origins other
// than the page's. The browser follows the Hub's redirect to the CDN itself,
// so only the browser can keep the token from it; this checks that it does.
// The same against the real Hub is in hf-network.test.js, with HF_TOKEN.
import { createServer } from "node:http";

import { expect, test } from "@playwright/test";

const COMMIT = "0123456789abcdef0123456789abcdef01234567";
const CHUNK = Array.from({ length: 100 }, (_, i) => i);

let seen = [];
let servers = [];
let endpoint;

/**
 * Listen on a free port of 127.0.0.1; the server's origin. A failed bind
 * rejects, and a bound server is recorded at once, for afterAll to close.
 */
async function listen(server) {
  await new Promise((resolve, reject) => {
    server.once("error", reject);
    server.listen(0, "127.0.0.1", () => {
      server.off("error", reject);
      resolve();
    });
  });
  servers.push(server);
  return `http://127.0.0.1:${server.address().port}`;
}

test.beforeAll(async () => {
  // As the CDN answers: any origin, any header in a preflight.
  const cdn = createServer((request, response) => {
    seen.push({
      to: "cdn",
      method: request.method,
      authorization: request.headers.authorization ?? null,
    });
    const cors = {
      "Access-Control-Allow-Origin": "*",
      "Access-Control-Allow-Headers": "*",
      "Access-Control-Allow-Methods": "*",
    };
    if (request.method === "OPTIONS") {
      response.writeHead(204, cors).end();
      return;
    }
    const range = /^bytes=(\d+)-(\d+)$/.exec(request.headers.range ?? "");
    const [start, end] = range
      ? [Number(range[1]), Number(range[2])]
      : [0, CHUNK.length - 1];
    const body = Buffer.from(CHUNK.slice(start, end + 1));
    response.writeHead(range ? 206 : 200, {
      ...cors,
      "Content-Length": body.length,
      ...(range && {
        "Content-Range": `bytes ${start}-${end}/${CHUNK.length}`,
      }),
    });
    response.end(request.method === "HEAD" ? undefined : body);
  });
  const cdnOrigin = await listen(cdn);

  // As the resolver answers: the page's origin, a token and a range in a
  // preflight, and a redirect to a signed URL of the CDN.
  const hub = createServer((request, response) => {
    seen.push({
      to: "hub",
      method: request.method,
      authorization: request.headers.authorization ?? null,
    });
    const cors = {
      "Access-Control-Allow-Origin": request.headers.origin ?? "*",
      "Access-Control-Allow-Headers": "authorization, range",
      Vary: "Origin",
    };
    if (request.method === "OPTIONS") {
      response.writeHead(204, cors).end();
      return;
    }
    const expires = Math.floor(Date.now() / 1000) + 3600;
    response
      .writeHead(302, {
        ...cors,
        Location: `${cdnOrigin}/xet/c/0?Expires=${expires}&Signature=x`,
      })
      .end();
  });
  endpoint = await listen(hub);
});

test.afterAll(() => {
  for (const server of servers) {
    server.closeAllConnections();
    server.close();
  }
});

test("the browser leaves the token behind on the redirect to the CDN", async ({
  page,
}) => {
  await page.goto("/bundle-test");
  await page.waitForLoadState("networkidle");
  seen = [];
  const result = await page.evaluate(
    async ({ endpoint, commit }) => {
      try {
        const ngffZarr = await import("./ngff-zarr.bundle.js");
        const store = await ngffZarr.createHfStore(
          `hf://datasets/org/repo@${commit}`,
          { endpoint, token: "hf_test" },
        );
        // Through the resolver and its redirect, then with the signed URL.
        const head = await store.getRange("/c/0", { offset: 0, length: 4 });
        const tail = await store.getRange("/c/0", { suffixLength: 4 });
        const whole = await store.get("/c/0");
        return {
          head: Array.from(head),
          tail: Array.from(tail),
          length: whole.length,
        };
      } catch (error) {
        return { error: `${error.name}: ${error.message}` };
      }
    },
    { endpoint, commit: COMMIT },
  );

  expect(result.error).toBeUndefined();
  expect(result).toEqual({
    head: CHUNK.slice(0, 4),
    tail: CHUNK.slice(96),
    length: CHUNK.length,
  });
  const toHub = seen.filter((r) => r.to === "hub" && r.method !== "OPTIONS");
  expect(toHub).toEqual([
    { to: "hub", method: "GET", authorization: "Bearer hf_test" },
  ]);
  const toCdn = seen.filter((r) => r.to === "cdn" && r.method !== "OPTIONS");
  // The followed redirect, then HEAD, a range and the whole file.
  expect(toCdn.map((r) => r.method)).toEqual(["GET", "HEAD", "GET", "GET"]);
  expect(seen.filter((r) => r.to === "cdn" && r.authorization)).toEqual([]);
});
