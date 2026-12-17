// SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC
// SPDX-License-Identifier: MIT
// Runs the tutorial's lessons in a browser, on Pyodide, as a reader would.
//
// The docs build runs each lesson on CPython and publishes it as a notebook on
// the JupyterLite site under lite/. For every lesson in docs/tutorial/, this
// opens its page in headless Chromium, follows the page's button "Run this
// lesson in your browser" to the notebook, chooses Run > Run All Cells and
// reads the result back through File > Download. A lesson fails when its
// notebook was not published, its page has no such button or the button opens
// another notebook, a dialog opens, a code cell is left without an execution
// count, an output is an error, no cell shows an image, or ngff-zarr did not
// come from the site's own wheel.
//
//   cd py && pixi run --as-is -e docs build-docs
//   cd ts && pixi run --as-is install         # once: Playwright comes from ts/
//   node scripts/docs/check_tutorial.mjs [--lesson reading] [--timeout 300]
//
// The notebooks reach jsDelivr (Pyodide), PyPI, esm.sh and the sample data's
// S3 buckets, as they do for a reader.
import { createReadStream, existsSync, mkdirSync, readdirSync, statSync } from "node:fs";
import { copyFile, readFile } from "node:fs/promises";
import { createServer } from "node:http";
import { createRequire } from "node:module";
import { basename, dirname, extname, join, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";

const repo = resolve(dirname(fileURLToPath(import.meta.url)), "../..");
const { values: options } = parseArgs({
  options: {
    site: { type: "string", default: join(repo, "docs/_build/html") },
    lesson: { type: "string", multiple: true },
    timeout: { type: "string", default: "300" },
    output: { type: "string" },
    help: { type: "boolean", short: "h" },
  },
});
if (options.help) {
  console.log(`usage: node scripts/docs/check_tutorial.mjs [options]

  --site <dir>      the built documentation (default: docs/_build/html)
  --lesson <name>   run only this lesson, e.g. reading; may be repeated
  --timeout <s>     time limit for one lesson, in seconds (default: 300)
  --output <dir>    keep each notebook as it was after the run, outputs included`);
  process.exit(0);
}
const timeout = Number(options.timeout) * 1000;
if (!(timeout > 0)) {
  console.error(`--timeout takes a number of seconds, not "${options.timeout}"`);
  process.exit(2);
}

const site = resolve(options.site);
if (!existsSync(join(site, "tutorial/index.html"))) {
  console.error(
    `no tutorial in ${site}; build the docs first:\n` +
      "  cd py && pixi run --as-is -e docs build-docs",
  );
  process.exit(2);
}
// The lessons are the sources, not what the site happens to publish: every
// docs/tutorial/<name>.md but the front page.
const sources = readdirSync(join(repo, "docs/tutorial"))
  .filter((file) => file.endsWith(".md") && file !== "index.md")
  .map((file) => basename(file, ".md"))
  .sort();
const missing = (options.lesson ?? []).filter((name) => !sources.includes(name));
if (missing.length || !sources.length) {
  console.error(`no such lesson: ${missing.join(", ")}; the lessons are: ${sources.join(", ")}`);
  process.exit(2);
}
const lessons = options.lesson ?? sources;
const launch = "Run this lesson in your browser";

// One Playwright for the repository: the one ts/package.json declares.
let chromium;
try {
  ({ chromium } = createRequire(join(repo, "ts/package.json"))(
    "@playwright/test",
  ));
} catch {
  console.error(
    "Playwright is not installed; it comes from the TypeScript package:\n" +
      "  cd ts && pixi run --as-is install",
  );
  process.exit(2);
}

const contentTypes = {
  ".css": "text/css",
  ".html": "text/html",
  ".ipynb": "application/json",
  ".js": "text/javascript",
  ".json": "application/json",
  ".mjs": "text/javascript",
  ".png": "image/png",
  ".svg": "image/svg+xml",
  ".wasm": "application/wasm",
};
// The site as a static host serves it. Every path asked for is kept, to tell
// where ngff-zarr was installed from.
const served = [];
const server = createServer((request, response) => {
  let path;
  try {
    path = decodeURIComponent(new URL(request.url, "http://localhost").pathname);
  } catch {
    response.writeHead(400).end();
    return;
  }
  let file = join(site, path);
  if (file.startsWith(site + sep) && existsSync(file) && statSync(file).isDirectory()) {
    file = join(file, "index.html");
  }
  if (!file.startsWith(site + sep) || !existsSync(file)) {
    response.writeHead(404).end();
    return;
  }
  served.push(path);
  response.writeHead(200, {
    "Content-Type": contentTypes[extname(file)] ?? "application/octet-stream",
    "Content-Length": statSync(file).size,
  });
  createReadStream(file).pipe(response);
});
await new Promise((listening) => server.listen(0, "127.0.0.1", listening));
const origin = `http://127.0.0.1:${server.address().port}`;

const text = (value) => (Array.isArray(value) ? value.join("") : (value ?? ""));
// eslint-disable-next-line no-control-regex
const plain = (value) => text(value).replace(/\x1b\[[0-9;]*m/g, "");
const indent = (value) =>
  value
    .trimEnd()
    .split("\n")
    .map((line) => `    ${line}`)
    .join("\n");

// What a cell printed, for a failure report.
function outputText(cell) {
  return (cell.outputs ?? [])
    .map((output) => {
      if (output.output_type === "stream") return plain(output.text);
      if (output.output_type === "error") {
        return plain((output.traceback ?? []).join("\n")) || `${output.ename}: ${output.evalue}`;
      }
      const data = output.data ?? {};
      return "text/plain" in data ? plain(data["text/plain"]) : `<${Object.keys(data).join(", ")}>`;
    })
    .join("\n");
}

function describeCell(number, cell) {
  const printed = outputText(cell);
  return (
    `  cell ${number}:\n${indent(text(cell.source))}` +
    (printed ? `\n  its output:\n${indent(printed)}` : "")
  );
}

// The problems of a notebook as it was after "Run All Cells".
function problems(notebook) {
  const found = [];
  const cells = notebook.cells.filter((cell) => cell.cell_type === "code" && text(cell.source).trim());
  let images = 0;
  cells.forEach((cell, index) => {
    const outputs = cell.outputs ?? [];
    const error = outputs.find((output) => output.output_type === "error");
    images += outputs.filter((output) => "image/png" in (output.data ?? {})).length;
    if (error) {
      // The Pyodide kernel names the class as "<class 'ValueError'>".
      const name = text(error.ename).replace(/^<class '(.*)'>$/, "$1");
      found.push(`raised ${name}: ${plain(error.evalue)}\n${describeCell(index + 1, cell)}`);
    } else if (cell.execution_count == null) {
      found.push(`a code cell did not run\n${describeCell(index + 1, cell)}`);
    }
  });
  // The first failure explains the cells after it: Run All stops there.
  if (found.length > 1) found.splice(1, found.length - 1, `${found.length - 1} more cells did not run`);
  if (!found.length && !images) found.push("no cell showed an image");
  return { found, cells: cells.length, images };
}

async function run(browser, lesson) {
  const context = await browser.newContext({ viewport: { width: 1280, height: 900 } });
  // The lesson's page, then the notebook its button opens.
  let page = await context.newPage();
  const requested = [];
  context.on("request", (request) => requested.push(request.url()));
  const deadline = Date.now() + timeout;
  const remaining = () => Math.max(deadline - Date.now(), 1);
  const dialog = async () => {
    const open = page.locator(".jp-Dialog");
    return (await open.count()) ? `a dialog opened: ${(await open.first().innerText()).trim()}` : "";
  };
  // The first of `done` (a selector's state) and a dialog, which fails the lesson.
  const until = async (what, done) => {
    while (!(await done())) {
      const opened = await dialog();
      if (opened) throw new Error(opened);
      if (Date.now() > deadline) throw new Error(`timed out after ${options.timeout} s ${what}`);
      await page.waitForTimeout(250);
    }
  };
  // "[*]:" while a cell is queued or running, "[3]:" once it ran, "[ ]:" before
  // and when the run stopped ahead of it. Only the cells near the viewport are
  // in the page, so the kernel's status in the toolbar has a say as well.
  const prompts = () => page.locator(".jp-CodeCell .jp-InputPrompt").allInnerTexts();
  const pending = async () =>
    (await prompts()).some((prompt) => prompt.includes("*")) ||
    (await page.locator(".jp-KernelStatus-spinner").count()) > 0;
  const choose = async (menu, item) => {
    await page.locator(".lm-MenuBar-itemLabel", { hasText: new RegExp(`^${menu}$`) }).click();
    await page.locator(".lm-Menu-itemLabel", { hasText: new RegExp(`^${item}$`) }).click();
  };
  const startedAt = Date.now();
  try {
    const notebook = `tutorial/${lesson}.ipynb`;
    if (!existsSync(join(site, "lite/files", notebook))) {
      throw new Error(`no notebook was published at lite/files/${notebook}`);
    }
    await page.goto(`${origin}/tutorial/${lesson}.html`);
    const button = page.getByRole("button", { name: launch, exact: true });
    if ((await button.count()) !== 1) throw new Error(`tutorial/${lesson}.html has no button "${launch}"`);
    [page] = await Promise.all([page.waitForEvent("popup", { timeout: remaining() }), button.click()]);
    const opened = new URL(page.url()).searchParams.get("path");
    if (opened !== notebook) throw new Error(`the button "${launch}" opens ${opened}, not ${notebook}`);
    await until("opening the notebook", async () => (await page.locator(".jp-CodeCell").count()) > 0);
    await choose("Run", "Run All Cells");
    await until("starting the run", async () => (await prompts()).some((prompt) => /[*\d]/.test(prompt)));
    // Every cell is queued at once, so the kernel is busy until the last one
    // ends or one raises; twice in a row rules out the moment between two cells.
    let idle = 0;
    await until("running the cells", async () => {
      idle = (await pending()) ? 0 : idle + 1;
      return idle >= 2;
    });
    const [download] = await Promise.all([
      page.waitForEvent("download", { timeout: remaining() }),
      choose("File", "Download"),
    ]);
    const saved = await download.path();
    if (options.output) {
      mkdirSync(options.output, { recursive: true });
      await copyFile(saved, join(options.output, `${lesson}.ipynb`));
    }
    const { found, cells, images } = problems(JSON.parse(await readFile(saved, "utf8")));
    const wheels = served.filter((path) => /^\/lite\/pypi\/ngff_zarr-[^/]+\.whl$/.test(path));
    const fromPyPI = requested.filter((url) =>
      /^https:\/\/(files\.pythonhosted\.org|pypi\.org)\/.*\/ngff_zarr-/.test(url),
    );
    if (!wheels.length || fromPyPI.length) {
      found.push(
        `ngff-zarr was not installed from the site's wheel (lite/pypi/): ` +
          (fromPyPI[0] ?? "no request for it"),
      );
    }
    const pyodide = requested.map((url) => /\/pyodide\/v([\d.]+)\//.exec(url)?.[1]).find(Boolean);
    const seconds = ((Date.now() - startedAt) / 1000).toFixed(0);
    return {
      found,
      summary: `${cells} code cells, ${images} images, ${seconds} s, Pyodide ${pyodide ?? "?"}`,
    };
  } catch (error) {
    // Still running, or never started: say where it stands.
    const running = await page
      .locator(".jp-CodeCell:has(.jp-InputPrompt:text-is('[*]:')) .jp-InputArea-editor")
      .first()
      .innerText({ timeout: 1000 })
      .catch(() => "");
    const where = running ? `\n  the cell that was running:\n${indent(running)}` : "";
    return { found: [`${error.message}${where}`], summary: "" };
  } finally {
    served.length = 0;
    await context.close();
  }
}

let failed = 0;
const browser = await chromium.launch();
try {
  for (const lesson of lessons) {
    const { found, summary } = await run(browser, lesson);
    if (found.length) {
      failed += 1;
      console.log(`FAIL ${lesson}: ${found.join("\n")}`);
    } else {
      console.log(`ok   ${lesson}: ${summary}`);
    }
  }
} finally {
  await browser.close();
  server.close();
}
console.log(
  failed
    ? `${failed} of ${lessons.length} lessons failed in the browser`
    : `${lessons.length} lessons ran in the browser`,
);
process.exit(failed ? 1 : 0);
