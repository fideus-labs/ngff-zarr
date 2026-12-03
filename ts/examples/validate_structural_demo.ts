// SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC
// SPDX-License-Identifier: MIT
/**
 * End-to-end demo of OME-Zarr metadata validation.
 *
 * Proves {@link validate} works on hand-built OME-Zarr 0.5 group attributes
 * with no network access and no test fixtures.
 *
 * It first builds a valid `[c, y, x]` two-level multiscales document and
 * confirms it passes. It then builds a broken copy for several rules, each
 * changing a single field, and confirms `validate` raises a
 * {@link ValidationError} that lists the expected problem code: `schema` for
 * the official JSON Schema, `NGFF-...` for the rule table.
 *
 * Run from the `ts/` directory:
 *
 *     node examples/validate_structural_demo.ts
 *
 * The process exits non-zero if the valid document is rejected, if a broken
 * copy is accepted, or if the expected code is missing, so the script doubles
 * as a self-checking smoke test.
 */

import { validate, ValidationError } from "../src/utils/validate.ts";

type Entry = {
  axes: { name: string; type: string }[];
  datasets: { path: string; coordinateTransformations: unknown[] }[];
};
type Document = { ome: { multiscales: Entry[]; [key: string]: unknown } };

/** A valid OME-Zarr 0.5 `[c, y, x]` two-level multiscales document. */
function buildValidDocument(): Document {
  return {
    ome: {
      version: "0.5",
      multiscales: [
        {
          axes: [
            { name: "c", type: "channel" },
            { name: "y", type: "space" },
            { name: "x", type: "space" },
          ],
          datasets: [
            {
              path: "0",
              coordinateTransformations: [
                { type: "scale", scale: [1.0, 1.0, 1.0] },
              ],
            },
            {
              path: "1",
              coordinateTransformations: [
                { type: "scale", scale: [1.0, 2.0, 2.0] },
              ],
            },
          ],
        },
      ],
    },
  };
}

/** One broken copy of the document and the code it should raise. */
interface InvalidCase {
  label: string;
  expectedCode: string;
  document: Document;
}

function buildInvalidCases(): InvalidCase[] {
  const cases: InvalidCase[] = [];
  const axis = (name: string, type: string) => ({ name, type });
  const broken = (
    label: string,
    expectedCode: string,
    edit: (document: Document, entry: Entry) => void,
  ) => {
    const document = buildValidDocument();
    edit(document, document.ome.multiscales[0]);
    cases.push({ label, expectedCode, document });
  };

  broken("six axes", "schema", (_, entry) => {
    entry.axes = [
      axis("t", "time"),
      axis("c", "channel"),
      axis("z", "space"),
      axis("y", "space"),
      axis("x", "space"),
      axis("w", "space"),
    ];
  });
  broken("two channel axes", "NGFF-AX-004", (_, entry) => {
    entry.axes = [
      axis("c", "channel"),
      axis("d", "channel"),
      axis("y", "space"),
      axis("x", "space"),
    ];
  });
  broken("length-2 scale vector", "NGFF-CT-004", (_, entry) => {
    entry.datasets[0].coordinateTransformations = [
      { type: "scale", scale: [1.0, 1.0] },
    ];
  });
  broken("translation before scale", "NGFF-CT-003", (_, entry) => {
    entry.datasets[1].coordinateTransformations = [
      { type: "translation", translation: [0.0, 0.0, 0.0] },
      { type: "scale", scale: [1.0, 2.0, 2.0] },
    ];
  });
  broken("coarser level with finer scale", "NGFF-DS-001", (_, entry) => {
    entry.datasets[0].coordinateTransformations = [
      { type: "scale", scale: [1.0, 2.0, 2.0] },
    ];
    entry.datasets[1].coordinateTransformations = [
      { type: "scale", scale: [1.0, 1.0, 1.0] },
    ];
  });
  broken("omero channel color 'xyz'", "NGFF-OM-001", (document) => {
    document.ome.omero = {
      channels: [
        {
          color: "xyz",
          window: { min: 0.0, max: 255.0, start: 0.0, end: 255.0 },
        },
      ],
    };
  });
  return cases;
}

/** Run the demo; return a process exit code (0 on full success). */
async function main(): Promise<number> {
  console.log("OME-Zarr metadata validation demo");
  console.log("=".repeat(64));

  try {
    await validate(buildValidDocument());
  } catch (error) {
    if (!(error instanceof ValidationError)) throw error;
    console.log(
      `UNEXPECTED: the valid document was rejected: ${error.message}`,
    );
    return 1;
  }
  console.log("valid [c, y, x] two-level document: passed validate");
  console.log("-".repeat(64));

  const cases = buildInvalidCases();
  let caught = 0;
  for (const { label, expectedCode, document } of cases) {
    try {
      await validate(document);
      console.log(`UNEXPECTED: ${JSON.stringify(label)} passed validate`);
      return 1;
    } catch (error) {
      if (!(error instanceof ValidationError)) throw error;
      const problem = error.problems.find((p) => p.code === expectedCode);
      if (problem === undefined) {
        const codes = error.problems.map((p) => p.code).join(", ");
        console.log(
          `UNEXPECTED codes for ${JSON.stringify(label)}: got ${codes}, ` +
            `expected ${expectedCode}`,
        );
        return 1;
      }
      caught += 1;
      console.log(`caught [${problem.code}] ${label}: ${problem.message}`);
    }
  }

  console.log("-".repeat(64));
  console.log(`caught ${caught}/${cases.length} expected problems`);
  return caught === cases.length ? 0 : 1;
}

if (import.meta.main) {
  process.exit(await main());
}
