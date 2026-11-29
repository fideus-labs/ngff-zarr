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
rules enforce OME-Zarr v0.4 MUSTs; the two v0.5 namespacing rules
(`zarr-format`, `ome-namespace`) fire only for v0.5 metadata and are inert (a
no-op) for v0.4. The three RFC 4 orientation rules (9–11) are normative from
OME-Zarr 0.9.dev1, which incorporates RFC-4 through `ome/ngff-spec#190`: they are
inert when the caller declares 0.4, 0.5 or 0.6, where RFC 4 has no normative
status, and stay on when no version is declared — a strictness choice. For the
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
| 3  | `axis-order` | images/multiscales | Moved to the rule table as `NGFF-AX-005` (axes ordered time, channel or custom, space); the JSON Schema checks the 2 or 3 space axes (at 0.6, or two or more `array` axes), and the writers keep that count. | v0.4: axes ordered time, then channel, then space, with 2 or 3 `space` axes. | `multiscales[0].axes[1]` |
| 4  | `axis-names-unique` | images/multiscales | Moved to the rule table as `NGFF-AX-001`, for every list of axes. | Every version: 0.4 and 0.5 state that the values of the `name` fields MUST be unique; 0.6 and 0.9.dev1 state they MUST be unique within the same coordinate system. | `multiscales[0].axes[2]` |
| 5 | `scale-length-mismatch` | images/multiscales | Moved to the rule table as `NGFF-CT-004` (0.4, 0.5: every `scale`/`translation` of the entry and its datasets has one value per axis); from 0.6 `NGFF-CT-015` measures each transformation against the coordinate systems it maps between. | v0.4: each scale/translation has exactly one entry per axis. | `multiscales[0].datasets[2].coordinateTransformations[0]` |
| 6 | `global-coord-transform-after-per-level` | images/multiscales | Exactly one `scale` per dataset is checked by the JSON Schema; the order is in the rule table as `NGFF-CT-003` (0.4, 0.5: a `translation` follows its `scale`); from 0.6 the schema checks the dataset transformations. | v0.4: each dataset defines exactly one scale; a translation follows its scale. | `multiscales[0].datasets[1].coordinateTransformations` |
| 7 | `dataset-order-highest-to-lowest` | images/multiscales | Moved to the rule table as `NGFF-DS-001`: no spatial scale of a dataset is smaller than in the dataset before it. The text orders the arrays by size; the scales stand in for it until the rules read the array headers. | v0.4: multiscale datasets ordered from highest to lowest resolution. | `multiscales[0].datasets[2]` |
| 8 | `omero-channel-color-format` | OMERO | Moved to the rule table as `NGFF-OM-001` (a channel `color` is six hexadecimal digits, 0.4 to 0.9.dev1) and `NGFF-OM-003` (each channel has a `color`, 0.5 and 0.6; the 0.4 schema requires it, and 0.9.dev1 makes it optional). | v0.4: OMERO channel color is 6 hex digits. | `omero.channels[0]` |
| 9 | `axis-orientation-anatomical-type` | RFC 4 orientation | Every declared spatial-axis `orientation` has `type` `anatomical`. Inert below 0.9.dev1 when the caller declares a version; kept on when none is given. | RFC 4 (normative from 0.9.dev1): an orientation's `type` is `anatomical`. No released spec below 0.9.dev1 adopts RFC 4, so enforcement without a declared version is a strictness choice, not a spec MUST of those versions. | `multiscales[0].axes` |
| 10| `axis-orientation-on-non-space` | RFC 4 orientation | An `orientation` is declared only on `space` axes, never on a non-spatial axis. Inert below 0.9.dev1 when the caller declares a version; kept on when none is given. | RFC 4 (normative from 0.9.dev1): orientation applies to spatial axes only. Same below-0.9.dev1 status as rule 9. | `multiscales[0].axes[0]` |
| 11| `axis-orientation-unique-axis` | RFC 4 orientation | No two spatial axes declare orientations describing the same anatomical axis. Inert below 0.9.dev1 when the caller declares a version; kept on when none is given. | RFC 4 (normative from 0.9.dev1): each spatial axis describes a distinct anatomical axis. Same below-0.9.dev1 status as rule 9. | `multiscales[0].axes` |
| 12| `zarr-format` | images/multiscales (v0.5) | A v0.5 entry implies a Zarr v3 store; a `zarr_format` value that leaked into the entry must be exactly `3`. Inert for v0.4. | v0.5: metadata is backed by a Zarr v3 store (`zarr_format == 3`). | `multiscales[0]` |
| 13| `ome-namespace` | images/multiscales (v0.5) | A v0.5 entry must not retain a group-level `ome` or `multiscales` wrapper key — the `ome` namespace wraps the group attributes, not each entry. Inert for v0.4. | v0.5: multiscales live under the top-level `ome` namespace, with `version` hoisted to `ome.version`. | `multiscales[0]` |
| 14| `plate-row-index-consistency` | HCS plate | Each well's `path` is `<row>/<column>`, naming declared row/column entries, with `rowIndex`/`columnIndex` equal to those entries' positions. | v0.4: well `rowIndex`/`columnIndex` match the named row/column positions in `plate.rows`/`plate.columns`. | `plate.wells[3]` |
| 15| `well-acquisition-missing` | HCS well | When the plate declares more than one acquisition, every well image references one via `acquisition`. | v0.4: with multiple acquisitions, each well image references an acquisition. | `well.images[0].acquisition` |

## Evaluation order and orchestrators

The rules are evaluated fail-fast: the first violation raises a
`ValidationError` and later rules do not run. Three orchestrators dispatch the
rules:

- **`validate_structural` / `validateStructural`** evaluates rules **9–13** (the
  RFC 4 orientation checks and the two v0.5 namespacing rules); rules 1–8 are
  in the rule table and the JSON Schema. The v0.5 namespacing rules (12 and
  13) run last and are inert for v0.4 input, and the orientation rules (9–11)
  are inert when the caller declares a version below 0.9.dev1. The orientation
  rules `axis-orientation-on-non-space` (10) and `axis-orientation-unique-axis`
  (11) fire only for specific axis shapes, so the linear fail-fast cascade for
  a v0.4-shaped metadata validated with no declared version is a 1-step
  sequence ending at `axis-orientation-anatomical-type`.
- **`validate_plate` / `validatePlate`** evaluates rule **14**
  (`plate-row-index-consistency`).
- **`validate_well` / `validateWell`** evaluates rule **15**
  (`well-acquisition-missing`), in the context of its parent plate.

The two HCS rules (14 and 15) are deliberately absent from the image
orchestrator's order; they operate on separate metadata objects. The exact
fail-fast sequence is locked by the parity tests described in [[parity]].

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
  `axis-orientation-anatomical-type`, `axis-orientation-on-non-space`,
  `axis-orientation-unique-axis`.
- **v0.5 namespacing** — `zarr-format`, `ome-namespace` (inert for v0.4).
- **HCS plate / well** — `plate-row-index-consistency`,
  `well-acquisition-missing`.
