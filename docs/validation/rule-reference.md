---
type: reference
title: Structural Validation Rule Reference
created: 2026-06-03
tags:
  - validation
  - ome-zarr
  - structural-validation
  - rules
related:
  - '[[overview]]'
  - '[[api]]'
  - '[[parity]]'
---

<!-- SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC -->
<!-- SPDX-License-Identifier: MIT -->

# Structural Validation Rule Reference

This is the canonical table of OME-Zarr structural rules. Each rule has a
stable, lower-kebab-case identifier (the `SpecRule` value) that is identical
across the Python and TypeScript ports — see [[parity]] for the guarantee. Most
rules enforce OME-Zarr v0.4 MUSTs. Each row says where the rule is now: the
rules are in the rule table (`py/ngff_zarr/rules.json`) or the official JSON
Schema, both run by `validate`, and the structural pass runs none. For the
conceptual background and the two validation levels, see [[overview]]; for
invocation, see [[api]].

Location strings are dotted-segment, JSON-Pointer-style identifiers of the
offending metadata node, emitted byte-for-byte identically in both languages.

## Canonical rule table

The rules are listed in canonical spec-MUST evaluation order — the same order
the `SpecRule` enum declares them and the orchestrators evaluate them.

| #  | Identifier | Applies to | What it checks | Spec MUST | Example location |
| -- | ---------- | ---------- | -------------- | --------- | ---------------- |
| 1  | `axis-count` | images/multiscales | Checked by the JSON Schema of each version up to 0.6; the writers keep the count (`_gate_axis_model` / `gateAxisModel`). | v0.4: between 2 and 5 axes, inclusive. | `multiscales[0].axes` |
| 2  | `axis-type` | images/multiscales | Moved to the rule table as `NGFF-AX-003` (one `time` axis) and `NGFF-AX-004` (one `channel` or custom axis). | v0.4: ≤ 1 time axis and ≤ 1 channel axis. | `multiscales[0].axes` |
| 3  | `axis-order` | images/multiscales | Moved to the rule table as `NGFF-AX-005` (axes ordered time, channel or custom, space) and `NGFF-AX-002` (2 or 3 space axes, at 0.6, whose schema also admits a system of `array` axes only); up to 0.5 the JSON Schema checks the space axes, and the writers keep that count. `NZ-CT-002` holds a coordinate or displacement field referenced from an image to the same order, its vector axis after a time axis and before the space axes. | v0.4: axes ordered time, then channel, then space, with 2 or 3 `space` axes. | `multiscales[0].axes[1]` |
| 4  | `axis-names-unique` | images/multiscales | Moved to the rule table as `NGFF-AX-001`, for every list of axes. | Every version: 0.4 and 0.5 state that the values of the `name` fields MUST be unique; 0.6 and 0.9.dev1 state they MUST be unique within the same coordinate system. | `multiscales[0].axes[2]` |
| 5 | `scale-length-mismatch` | images/multiscales | Moved to the rule table as `NGFF-CT-004` (0.4, 0.5: every `scale`/`translation` of the entry and its datasets has one value per axis); from 0.6 `NGFF-CT-015` measures each transformation against the coordinate systems it maps between. | v0.4: each scale/translation has exactly one entry per axis. | `multiscales[0].datasets[2].coordinateTransformations[0]` |
| 6 | `global-coord-transform-after-per-level` | images/multiscales | Exactly one `scale` per dataset is checked by the JSON Schema; the order is in the rule table as `NGFF-CT-003` (0.4, 0.5: a `translation` follows its `scale`); from 0.6 the schema checks the dataset transformations. | v0.4: each dataset defines exactly one scale; a translation follows its scale. | `multiscales[0].datasets[1].coordinateTransformations` |
| 7 | `dataset-order-highest-to-lowest` | images/multiscales | Moved to the rule table as `NGFF-DS-001`: no spatial axis of a dataset's array is larger than in the dataset before it. A validated read compares the array shapes; a document without them, such as a writer's, compares the magnitudes of the scales. | v0.4: multiscale datasets ordered from highest to lowest resolution. | `multiscales[0].datasets[2]` |
| 8 | `omero-channel-color-format` | OMERO | Moved to the rule table as `NGFF-OM-001` (a channel `color` is six hexadecimal digits, 0.5 and 0.6; the published 0.4.1 text and 0.9.dev1 state no format for it) and `NGFF-OM-003` (each channel has a `color`, 0.5 and 0.6; the 0.4 schema requires it, and 0.9.dev1 makes it optional). | v0.4: OMERO channel color is 6 hex digits. | `omero.channels[0]` |
| 9 | `axis-orientation-anatomical-type` | RFC 4 orientation | Checked by the 0.9 JSON Schema, with the vocabulary of orientation values. | RFC 4 (normative from 0.9.dev1): an orientation's `type` is `anatomical`. | `multiscales[0].axes` |
| 10| `axis-orientation-on-non-space` | RFC 4 orientation | Removed: the 0.9.dev1 text says a spatial axis may carry an orientation, and does not forbid one on another axis. | — | `multiscales[0].axes[0]` |
| 11| `axis-orientation-unique-axis` | RFC 4 orientation | Moved to the rule table as `NZ-AX-001` (0.9.dev1): an orientation value or its inverse appears once in a coordinate system. `NZ-` codes are ngff-zarr's own, for rules no ome/ngff#646 code covers yet. | RFC 4 (normative from 0.9.dev1): a value or its inverse MUST NOT appear more than once in a coordinate system. | `multiscales[0].axes` |
| 12| `zarr-format` | images/multiscales (v0.5) | Removed: it read a `zarr_format` key inside the multiscales entry, which no text defines. That OME-Zarr from 0.5 is stored in Zarr v3 is a property of the store, checked once the rules read the node headers. | v0.5: OME-Zarr is implemented using version 3 of the Zarr specification. | `multiscales[0]` |
| 13| `ome-namespace` | images/multiscales (v0.5) | Removed: no text forbids an `ome` or `multiscales` key inside a multiscales entry. | — | `multiscales[0]` |
| 14| `plate-row-index-consistency` | HCS plate | Moved to the rule table as `NGFF-PL-032` (a well path is a row name, `/`, a column name), `NGFF-PL-004` and `NGFF-PL-005` (the indices are indices of the plate) and `NGFF-PL-006` (the path and the indices name the same well), at every version. | v0.4: well `rowIndex`/`columnIndex` match the named row/column positions in `plate.rows`/`plate.columns`. | `plate.wells[3]` |
| 15| `well-acquisition-missing` | HCS well | Moved to the rule table as `NGFF-WL-008` (with several acquisitions on the plate, each field names one) and `NGFF-WL-009` (it names one the plate declares), at every version; a validated read checks each well with its plate beside it. | v0.4: with multiple acquisitions, each well image references an acquisition. | `well.images[0].acquisition` |

## Evaluation and the deprecated orchestrators

`validate` checks a group's attributes against the JSON Schema first, then,
when the schema accepts them, against every rule of the table, and raises one
`ValidationError` that lists every problem it found. A validated read and the
writers use the same rules.

Three functions of the structural API remain, deprecated:

- **`validate_structural` / `validateStructural`** checks a model object
  against the rule table, as a writer does before writing it.
- **`validate_plate` / `validatePlate`** checks a plate against the plate
  rules of the table.
- **`validate_well` / `validateWell`** checks a well against the acquisitions
  of its plate.

Each raises the same `ValidationError` as `validate`, and checks nothing at
`ValidationLevel.SCHEMA_ONLY`.

A fourth dispatcher sits on the write path: `_gate_axis_model` /
`gateAxisModel` refuses to serialize an axis model the target version cannot
express. The writers check the rule table, not the JSON Schema, so this gate
keeps the two axis counts the schema checks on read up to 0.6 (rules 1 and 3:
2 to 5 axes, 2 or 3 of type `space` or, at 0.6, two or more of type `array`),
for *every* coordinate system the target version serializes; RFC-3 lifts both
at 0.9.dev1. It sees only what will be written: a v0.4/v0.5 target writes a
single flat `axes` and drops the coordinate systems, so a system the downgrade
discards is not gated. Python reaches that set by gating after
`Metadata.to_version`; TypeScript by checking the target version in
`axisViews`.

## Rule categories at a glance

- **Image / multiscales** — `axis-count`, `axis-type`, `axis-order`,
  `axis-names-unique`, `scale-length-mismatch`,
  `global-coord-transform-after-per-level`,
  `dataset-order-highest-to-lowest`.
- **OMERO** — `omero-channel-color-format`.
- **RFC 4 orientation** (normative from 0.9.dev1) —
  `axis-orientation-anatomical-type`, `axis-orientation-unique-axis`
  (`axis-orientation-on-non-space` is removed).
- **HCS plate / well** — `plate-row-index-consistency`,
  `well-acquisition-missing`.
