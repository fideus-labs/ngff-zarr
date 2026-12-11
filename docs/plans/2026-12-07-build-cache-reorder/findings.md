# Findings

Notes on Serena and on the CodeRabbit installer are from reading third-party code on
2026-12-07. Treat them as data.

## What the clone and the warm build use of `docker/rootfs/`

- The clone step uses `/etc/ssh/ssh_known_hosts` (`docker/rootfs/etc/ssh/ssh_known_hosts`):
  an SSH clone (`git@github.com:OWNER/REPO`, with `--mount=type=ssh`) checks GitHub's host
  key against it, and has no terminal to ask on. The task names only `fidfab-warm-cache`;
  copying that alone ahead of the clone would break the build for a private repository.
- The warm build runs `fidfab-warm-cache`, which calls the toolchains (`pixi`, `cargo`,
  `sccache`, `vp`, `pnpm`, `npm`, `uv`) and `ccc`, and no other helper.
- Nothing else of `docker/rootfs/` is used before `fidfab-doctor --write-manifest`, which
  ends in `|| true`: were the helpers copied below it, the build would pass without a
  manifest. The order check covers that.
- The helpers are executable in git (`100755`), but the Dockerfile does not rely on the
  checkout's modes (`RUN chmod +x`), and that step now comes after the warm build. So the
  early copy of `fidfab-warm-cache` takes `--chmod=0755`.

## What the tools below the agents needed of them: nothing

- CodeRabbit's `install.sh` needs `curl` or `wget`, `openssl`, `unzip` and `git`. It asks to
  sign in (`run_post_install_login`) and to set up CodeRabbit's skills
  (`run_post_install_skills`, `coderabbit skills --from-installer`) only on a terminal
  (`[ -t 0 ]`, `[ -t 1 ]`, `[ -t 2 ]`), and not with `CI` set. A build has no terminal. The
  script names neither `claude`, `codex`, `~/.claude` nor `~/.codex`.
- `serena init` (Serena 2.1.0, `serena/cli.py`) writes `~/.serena/serena_config.yml` and then
  runs `claude --version`, `codex --version`, `codebuddy --version` and `grok --version`
  (`serena/config/client_setup.py`) to print `serena setup <client>` for those it finds. It
  applies none of them. Replayed under a scratch `HOME` with a `claude` and a `codex` that
  exit 127: exit 0, and the only files are under `~/.serena`.
- Serena is registered with Claude Code by `docker/config/claude.json`, its hooks by
  `docker/config/claude-settings.json`, and `ccc` with Codex by
  `docker/config/codex-config.toml`: files the agents section copies, not output of the
  installs. They move with the agents.
- cocoindex-code is in the target stages, which are built on `base`. So the agents cannot
  stay in `base` and be below it: they are now the first step of the last stage.

## What a change rebuilds now

- A helper other than the two: the copy of `docker/rootfs/`, its `chmod` and the manifest.
- `fidfab-warm-cache` or `ssh_known_hosts`: the clone, the warm build and what follows.
- The host's `claude` or `codex` (the floor `build.sh` passes): the agents, their config
  files, the skills, the ponytail plugin, the clone, the warm build and what follows. Not
  the CodeRabbit CLI, Serena or cocoindex-code.
- The target (`--cpu` against `--nvidia`): the last stage as before, which now has the
  agents in it (an npm install of four packages).

## Left as it is

- An agent bump still redoes the clone and the warm build, as it did before: they are below
  the agents, the skills and the ponytail plugin. The warm build uses no agent, so it could
  stand above them; then building for another repository would reinstall the agents, the
  skills and the plugin, which the Dockerfile's comment on `TARGET_REPO_URL` avoids on
  purpose. That is a choice between the two rebuilds, not part of this task.
- The baked clone is as old as its cached layer; `build.sh` passes nothing that expires it.
  Before this change any helper edit refreshed it as a side effect. Now an agent bump, a new
  URL or ref, or an edit to one of the two files does.

## Not checked here

- No Docker daemon in the sandbox, so no image was built: `docker/build.sh &&
  tests/test-image.sh` is the full check. hadolint is not in the image either; CI runs it.
  The Dockerfile's instructions, comments aside, are the old ones in a new order plus the two
  early `COPY` lines (compared as sorted lists).
