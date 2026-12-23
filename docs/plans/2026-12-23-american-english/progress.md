# Progress

## 2026-12-23

- Studied: a list of every word in the tracked files, read by word family; vocabulary, dates,
  link anchors and the rendered graphs searched separately.
- Replaced the British forms in 68 files with a script that takes whole words and leaves
  capitals alone (`CANCELLED`), read the diff, and synced the component copies.
- Added the rule to AGENTS.md, under Style.

| Check | Result |
|---|---|
| The tests of `tests/` that run without the image (15), each on its own | pass |
| `validate-workflows.sh`: its tests and its inline checks, run apart; `fabro validate` on the four workflows with the pinned 0.451.0-nightly.1 (`scripts/fabro-version.sh install`) | pass |
| `scripts/sync-components.sh --check`, `shellcheck -S warning`, `node --check` | pass |
| `docker/build.sh && tests/test-image.sh` | not run: no docker daemon in the sandbox. In `docker/Dockerfile` and `tests/test-tools.sh` only comments changed |
