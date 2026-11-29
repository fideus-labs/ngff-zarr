---
type: reference
title: Validation Overview
created: 2026-06-03
tags:
  - validation
  - ome-zarr
  - structural-validation
related:
  - '[[rule-reference]]'
  - '[[api]]'
  - '[[parity]]'
---

<!-- SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC -->
<!-- SPDX-License-Identifier: MIT -->

# Validation Overview

ngff-zarr checks OME-Zarr metadata in one way, the same in Python and
TypeScript. A validated read (`from_ome_zarr(store, validate=True)`,
`fromOmeZarr(store, { validate: true })`), the `validate` function, the MCP
validation tool and the oztest dingus all run the same two steps on each group:

1. The official JSON Schema of each kind of OME-Zarr Metadata the group holds,
   at the version it declares (the schemas the ngff-spec repository publishes,
   bundled with the package).
2. Once the schema accepts the group, the rule table: the MUSTs of the text
   that a JSON Schema cannot state. The rules read the document with the
   rotation and affine matrices it keeps in arrays loaded inline, and with
   the header (shape and data type) of the array each dataset names.

Every problem found is reported in one `ValidationError`, whose `problems`
list each broken rule by its code (or `schema`), its message and the group.

The writers run the second step, the rule table, on what they are about to
write; they do not run the schema, and keep the two axis counts it would check
(see below).

## The rule table

The table is `py/ngff_zarr/rules.json`; the TypeScript port reads a copy
generated from it. Each rule lists:

- its code: an `NGFF-` code of the ome/ngff#646 registry, or an `NZ-` code of
  ngff-zarr's own for a rule no registry code covers yet;
- the versions whose text states it, and a link to the line of each text;
- documents that break it (`examples`) and documents that must not (`valid`),
  which both ports check.

What the table holds is what a schema cannot say: a length that depends on
another list (one `scale` value per axis), an order across list items (datasets
from finest to coarsest), uniqueness within a list (axis names), references
between names, and properties of the stored arrays. A MUST a schema can state
belongs upstream in the schema; until it is there, it may have a table row.

See [[rule-reference]] for where each former structural rule is now, [[api]]
for how to call validation, and [[parity]] for how both ports are kept equal.

## What is left of the structural pass

The structural pass runs no rule. A validated HCS read checks each well with
its plate beside it, so the rules that compare the two (the acquisitions its
fields name) run on that pair. The writers keep the two axis counts of the schema (2 to 5 axes, 2 or 3 of type `space`)
because they do not run the schema. The scene writer, and a validated scene
read, also resolve each reference that names an image's coordinate system
(`NGFF-SC-007`) and check the transformation against it; the writer also
refuses an image it is given that no transformation links (`NGFF-CT-042`).
Those checks need the images, which the scene document does not hold. A
transformation model refuses parameters that break its own constraints (a
`mapAxis` that is not a permutation, a repeated `byDimension` output axis)
when it is built or read. `validate_structural` / `validateStructural`,
`validate_plate` / `validatePlate`, `validate_well` / `validateWell`,
`SpecRule`, `ValidationLevel` and `ValidateOptions` stay until the structural
API is removed; the three functions run no rule.

## Out of scope

Validation reads the metadata, the array headers and the small arrays that
hold rotation and affine matrices, never image data. The writers check the
document they are about to write, which holds no array header: the arrays
they write follow from the images.
