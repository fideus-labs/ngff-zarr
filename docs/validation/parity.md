---
type: reference
title: Cross-Language Parity Guarantee
created: 2026-06-03
tags:
  - validation
  - ome-zarr
  - parity
  - cross-language
  - testing
related:
  - '[[overview]]'
  - '[[rule-reference]]'
  - '[[api]]'
---

<!-- SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC -->
<!-- SPDX-License-Identifier: MIT -->

# Cross-Language Parity Guarantee

The Python and TypeScript ports give the same verdict on the same metadata.
Both read one rule table, `py/ngff_zarr/rules.json`, run the same official JSON
Schemas, and check every rule against the same examples. For the rules, see
[[rule-reference]]; for usage, see [[api]].

## The rule table

Each rule of `rules.json` lists its code, the versions whose text states it,
the line of each text, documents that break it (`examples`) and documents that
must not (`valid`). Both suites run every example through the schema and the
rules:

| Language   | Test file |
| ---------- | --------- |
| Python     | `py/test/test_rules.py` |
| TypeScript | `ts/test/rules_test.ts` |

An example passes the schema of its version, and its rule fires on it; a valid
example raises no problem at all. TypeScript also checks that its generated
`schemas/ngff_rules.ts` is the table the Python package bundles. The oztest
corpus adds a third check: both ports refuse the same attribute documents
(`ts/test/oztest_test.ts`).

## The structural identifiers

The structural pass keeps only the HCS well rule. Its `SpecRule` identifiers and
`ValidationLevel` values stay, pinned as identical literals in
`py/test/test_structural_validation_parity.py` and
`ts/test/structural_validation_parity_test.ts`, until the structural API is
removed:

1. `axis-count`
2. `axis-type`
3. `axis-order`
4. `axis-names-unique`
5. `scale-length-mismatch`
6. `global-coord-transform-after-per-level`
7. `dataset-order-highest-to-lowest`
8. `omero-channel-color-format`
9. `axis-orientation-anatomical-type`
10. `axis-orientation-on-non-space`
11. `axis-orientation-unique-axis`
12. `zarr-format`
13. `ome-namespace`
14. `plate-row-index-consistency`
15. `well-acquisition-missing`

Rules 1–9, 11 and 14 are in the rule table and the JSON Schema; 10, 12 and 13
are removed (see [[rule-reference]]).

Member spelling follows each language's convention: TypeScript uses a
PascalCase const object (`SpecRule.AxisCount`, `ValidationLevel.Strict`),
Python an `UPPER_SNAKE` `str, Enum` (`SpecRule.AXIS_COUNT`,
`ValidationLevel.STRICT`). The `.value` strings are identical.
