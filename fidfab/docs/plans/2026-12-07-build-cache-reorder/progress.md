# Progress

- 2026-12-07: Survey done; see `findings.md`. The clone step needs
  `/etc/ssh/ssh_known_hosts` from `docker/rootfs/` as well, which the task does not name.
  CodeRabbit's installer and `serena init` use no agent; `serena init`, replayed under a
  scratch `HOME` with a `claude` and a `codex` that exit 127, exits 0 and writes only
  `~/.serena`. Plan written.
- 2026-12-07: `docker/Dockerfile`: the agents section (the npm install, the three config
  files, `CODEX_HOME`) is the first step of the last stage, below the CodeRabbit CLI and
  Serena (`base`) and cocoindex-code (the target stages). `ssh_known_hosts` and
  `fidfab-warm-cache` (`--chmod=0755`) are copied above the clone; `COPY docker/rootfs/ /`
  and its `chmod` are below the warm build, above the manifest step. Comments aside, the
  sorted lines of the old and the new Dockerfile differ by the two early `COPY` lines only.
- 2026-12-07: `tests/test-build.sh`: eight checks of the order (`order_check`, the list of
  `docker/rootfs` paths copied above the warm build, and the `--chmod`). 76 checks pass on
  the tree. On copies of the tree they fail for the merge base's Dockerfile (seven of the
  eight; its `COPY docker/rootfs/ /` is above the manifest step) and for each of ten
  reordered Dockerfiles: `docker/rootfs/` copied above the clone; the host keys not copied,
  or copied after the clone; no `--chmod`; no copy of `docker/rootfs/`, or one below the
  manifest step; one more directory copied early; the agents above CodeRabbit, above Serena,
  above the target stages.
- 2026-12-07: `docs/setup.md` (step 4: what an agent bump and a helper edit rebuild),
  `docs/testing.md` (the row of `tests/test-build.sh`), AGENTS.md (the order and its reason,
  with the test that holds it).
- 2026-12-07: Checks: `tests/test-build.sh` exit 0 (76 ok), `shellcheck -S warning` on all
  scripts, `node --check tests/acp-smoke.mjs`, `scripts/sync-components.sh --check`. Not run:
  an image build and `tests/test-image.sh` (no Docker daemon), hadolint (not in the image; CI
  runs it), `tests/validate-workflows.sh` (no `fabro`; no workflow changed).
- 2026-12-07: After the Codex review (by Gemini): the three tools are checked above
  `ARG CLAUDE_CODE_VERSION` and `ARG CODEX_VERSION`, not above the npm install, since every
  `RUN` after an `ARG` reruns when it changes; and the helpers' `chmod` below
  `COPY docker/rootfs/ /` and above the manifest step, whose `|| true` would hide a helper
  that is not executable. 80 checks pass on the tree; on copies they fail with the two `ARG`s
  moved into `base` above CodeRabbit (the old checks passed that), with the `chmod` below the
  manifest step and with it above the copy.
- 2026-12-07: After the Claude review: the ponytail plugin is checked below Claude Code's
  npm install and below `COPY docker/config/claude.json` (its step runs `claude` and copies
  `/root/.claude.json`); the old test passed a Dockerfile with the plugin's block above
  `ARG CLAUDE_CODE_VERSION`. The skills need neither agent (skills CLI 1.10.1, given `-a`,
  writes `~/.claude/skills` and `~/.agents/skills`), so their place is not checked and the
  Dockerfile's comment says so. The list of `docker/rootfs` copies above the warm build now
  counts `ADD` as well as `COPY`, and a source that holds `docker/rootfs` (`.`, `./`,
  `docker`, `docker/`), not `--from`: `COPY docker/ /opt/docker-src/`, `ADD docker/rootfs/ /`,
  `COPY . /opt/src`, `COPY ./docker/rootfs /` and a copy of another helper above the clone
  fail it; a `--from` copy and a copy of `docker/config` there do not. 82 checks pass on the
  tree. `docs/setup.md` says that an agent bump redoes the warm build, the longest step, and
  why the clone stays below the agents.
- 2026-12-07: After the second Claude review: `task_plan.md`'s acceptance criteria give the
  test's count as it now stands (82) and refer to this log for the reordered copies, whose
  number grew with each review. The test still fails the merge base's Dockerfile (ten FAILs,
  exit 1).
- 2026-12-07: After the third Claude review: `fidfab-warm-cache` is best effort, so another
  helper or a file of `/usr/local/lib/fidfab` it used would be missing at the warm build and
  only logged, leaving a cold cache in a green build. `tests/test-build.sh` now checks that it
  names no file of `docker/rootfs/` but the two copied early (by name, as a word) and no
  directory named `fidfab` there (by its path in the image), from the tree, so a file added
  later counts too. 83 checks pass on the tree. On copies it fails with the helper calling
  `fidfab-state`, `gh` or a `.jq` of `/usr/local/lib/fidfab` (by path or by name), globbing
  that directory, or naming another helper in a comment. The helper's header says it.
