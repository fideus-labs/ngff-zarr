# Findings

- Spelled by others, so kept: GitHub's check conclusion `CANCELLED` (`checks.jq`,
  `pr_summary.py`, the test fixtures) and the attribute `aria-labelledby` (the report's SVG).
- `docs/graphs/*.svg` and the reports in `docs/examples/pr-summary/` hold no British spelling.
- Renamed with the prose, and read nowhere outside their file: the key `canceled` of a check
  entry inside `pr_summary.py`, and fixture names in `tests/test-pr-steward.sh`
  (`labeled*.json`) and `tests/test-pr-summary.sh` (`data/color.txt`, `tools/color.sh`,
  `summarized`).
- Messages that changed: `fidfab-pr-label` ("labeled"), `fidfab-pr-reply --preview` ("failed
  afterward"), `fidfab-bootstrap` ("materialized") and `fidfab-pr-summary` ("nothing to
  summarize"). No helper or graph reads them; the tests that do changed with them.
- Beyond spelling: "period" for the mark that ends a sentence, "afterward" without the s, and
  one date, "November 10, 2026" (`docs/workflows.md`).
