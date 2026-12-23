# Change summary: an example

The change summary fidfab writes for a pull request ([docs/pr-summary.md](../../pr-summary.md)),
here for a change of fidfab's own: pull request #65, which moved a run's review records from
a comment on the pull request to a pull request artifact.

| File | What it is |
|---|---|
| `summary.json` | The explanation, as the `explain` stage of a run writes it: prose, a diagram as nodes and edges, a code tour and a verification table, each tied to the ids of collected facts. This one was written for the example, from the diff, by the agent that built the feature. |
| `report.html` | The report a run publishes as the pull request artifact `change-summary`: one file, no script, no request to anywhere. Open it in a browser. |
| `report.md` | The same report in Markdown, published instead where GitHub does not take the HTML. |
| `description.md` | The section a run keeps in the pull request's description, between its two markers. |
| `producer/` | An evidence producer and its declaration, to copy to a repository's root: see "Evidence producers" in docs/pr-summary.md. Not part of the reports here. |

## Reproduce it

The three reports are rendered from `summary.json` and from the facts of two commits, with
no model and no request to GitHub. In a clone that has the history of `main`:

```sh
SOURCE_DATE_EPOCH=1797724800 docker/rootfs/usr/local/bin/fidfab-pr-summary \
  --dir /tmp/change-summary dry-run \
  --base e95c0311083ceaf0ff134c1bca876842b503d791 \
  --head d60397ee72017c38e0312dfcefbddd8a89ca9d59 \
  --summary docs/examples/pr-summary/summary.json
```

`/tmp/change-summary/` then holds the three files, byte for byte where `origin` is
`https://github.com/fideus-labs/fidfab` (the links are made from it), beside `facts.json`,
the facts the explanation was held to. `SOURCE_DATE_EPOCH` fixes the time the report says it
was collected at. `tests/test-pr-summary.sh` renders them again and compares.

Without `--summary` the same command renders the summary from the facts alone: what a run
publishes when its model writes no summary that holds.

## What it shows, and what it does not

- The base is named for the example (`--base`), which the report says: a run compares the
  head with its merge base.
- A dry run reads no checks, and these two commits have no review records of a run in this
  clone. So every row of the verification table is `unknown` or `unavailable`: the report
  claims no passing test, since nothing collected shows one.
- No evidence producer ran, so there is no measurement and no figure.
