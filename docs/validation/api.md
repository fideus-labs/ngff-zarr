---
type: reference
title: Validation API
created: 2026-06-03
tags:
  - validation
  - ome-zarr
  - api
  - python
  - typescript
related:
  - '[[overview]]'
  - '[[rule-reference]]'
  - '[[parity]]'
---

<!-- SPDX-FileCopyrightText: Copyright (c) Fideus Labs LLC -->
<!-- SPDX-License-Identifier: MIT -->

# Validation API

How to validate OME-Zarr metadata from Python and TypeScript. For what is
checked see [[overview]], and for where each former structural rule is now see
[[rule-reference]].

Validation is **opt-in** on read and runs the official JSON Schema, then the
rule table, on each group (see [[overview]]). Every check raises the same
`ValidationError`. Its `problems` lists each way the metadata breaks the
specification, as a `Problem` with a `code` (a rule code, or `schema` for the
official JSON Schema), a `message` and the `path` of the group. The HCS rules
raise a subclass that also carries `rule` and `location`.

## Python

**Validate on read** with `from_ome_zarr(store, validate=True)` (the `validate`
keyword defaults to `False`); `from_hcs_zarr` takes the same keyword. The
`ValidationError` propagates unchanged:

```python
from ngff_zarr import from_ome_zarr, ValidationError

try:
    multiscales = from_ome_zarr("image.ome.zarr", validate=True)
except ValidationError as exc:
    for problem in exc.problems:
        print(problem.code, problem.path, problem.message)
```

**Validate group attributes** with `validate(attributes, version=None,
model=None, strict=False)`. It checks them at the version they declare unless
`version` is given; `model` names a schema the group is read as (`image`,
`label`, `plate`, `well`, `scene`) even when the attributes lack its key, and
`strict` uses the `strict_*` schemas where they exist:

```python
from ngff_zarr import validate

validate({"ome": {"version": "0.5", "multiscales": [...]}})
```

## TypeScript

**Validate on read** with `fromOmeZarr(store, { validate: true })` (the
`validate` option defaults to `false`). A `ValidationError` propagates
unchanged; any other read failure is wrapped as
`Error("Failed to read OME-Zarr: <message>")`:

```typescript
import { fromOmeZarr, ValidationError } from "@fideus-labs/ngff-zarr";

try {
  const multiscales = await fromOmeZarr(url, { validate: true });
  // ... use multiscales.images / multiscales.metadata
} catch (err) {
  if (err instanceof ValidationError) {
    for (const problem of err.problems) console.error(problem.code, problem.message);
  }
}
```

**Validate group attributes** with `await validate(attributes, version?,
model?)`, which throws a `ValidationError`.

## Public surface summary

| Symbol | Python (`ngff_zarr`) | TypeScript (`@fideus-labs/ngff-zarr`) |
| ------ | -------------------- | ------------------------------------- |
| Validate on read | `from_ome_zarr(store, validate=True)` | `fromOmeZarr(store, { validate: true })` |
| Attributes check | `validate` | `validate` |
| Error type | `ValidationError` | `ValidationError` |
| HCS plate rules | `validate_plate` | `validatePlate` |
| HCS well rules | `validate_well` | `validateWell` |
| Kept until removed | `validate_structural` (runs no rule), `SpecRule`, `ValidationLevel`, `ValidateOptions` | `validateStructural` (runs no rule), `SpecRule`, `ValidationLevel`, `ValidateOptions` |
