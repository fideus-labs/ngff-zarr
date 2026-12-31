# syntax=docker/dockerfile:1.7
#
# fidfab sandbox image
#
# A locally built Ubuntu 26.04 image that Fabro uses as its Docker sandbox.
# Everything an agent needs is preinstalled so no network installs happen at
# run time: pixi, Rust (with sccache), Vite+, Claude Code, Codex, CodeRabbit
# CLI, the ACP adapters for Claude Code and Codex, Serena (for Claude),
# cocoindex-code (for Codex), the planning-with-files / CodeRabbit / Cloudflare
# security skills, the ponytail plugin (for Claude), and a warmed clone of the
# target repository.
#
# Build with ./docker/build.sh (see docs/setup.md step 4).

ARG UBUNTU_VERSION=26.04
# The hardware the image is for, nvidia or cpu: it names the stage that installs
# cocoindex-code (see there). docker/build.sh passes it. It is declared here because a FROM
# reads it, and that keeps it out of every step's environment: a changed value rebuilds
# nothing above those stages.
ARG FIDFAB_TARGET=cpu
FROM ubuntu:${UBUNTU_VERSION} AS base

# Build arguments are declared just above the step that uses them: every RUN
# after an ARG sees it in its environment, so declaring one earlier would make
# a changed value rebuild every layer in between. The toolchain and agent pins
# float ("stable", "latest"), which is fine for a local image; pin them for
# reproducibility (see build.sh).

ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    TZ=UTC

# Installer pipelines below (`curl … | bash`) must fail the build when the
# download fails, not just when the shell step does.
SHELL ["/bin/bash", "-o", "pipefail", "-c"]

# ---------------------------------------------------------------------------
# Base system
# ---------------------------------------------------------------------------
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl wget git git-lfs gnupg lsb-release \
        build-essential pkg-config cmake ninja-build clang lld lldb gdb \
        libssl-dev libclang-dev llvm-dev \
        python3 python3-venv python3-pip pipx \
        jq ripgrep fd-find fzf tree unzip zip xz-utils zstd \
        openssh-client sudo tini procps less vim-tiny shellcheck \
    && ln -sf /usr/bin/fdfind /usr/local/bin/fd \
    && rm -rf /var/lib/apt/lists/*

# GitHub CLI (used by the PR and steward stages)
RUN curl -fsSL https://cli.github.com/packages/githubcli-archive-keyring.gpg \
        | dd of=/usr/share/keyrings/githubcli-archive-keyring.gpg \
    && echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/githubcli-archive-keyring.gpg] https://cli.github.com/packages stable main" \
        > /etc/apt/sources.list.d/github-cli.list \
    && apt-get update && apt-get install -y --no-install-recommends gh \
    && rm -rf /var/lib/apt/lists/*

# Docker CLI (for workflows that build or run containers from inside the sandbox).
# The apt suite is the base image's codename so UBUNTU_VERSION stays a real override.
RUN install -m 0755 -d /etc/apt/keyrings \
    && curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc \
    && codename="$(. /etc/os-release && echo "$VERSION_CODENAME")" \
    && echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu ${codename} stable" \
        > /etc/apt/sources.list.d/docker.list \
    && apt-get update && apt-get install -y --no-install-recommends docker-ce-cli docker-buildx-plugin docker-compose-plugin \
    && rm -rf /var/lib/apt/lists/*

# Node.js (Claude Code, Codex, the ACP adapters and the skills CLI are npm packages)
ARG NODE_MAJOR=22
RUN curl -fsSL https://deb.nodesource.com/setup_${NODE_MAJOR}.x | bash - \
    && apt-get install -y --no-install-recommends nodejs \
    && npm install -g npm@latest \
    && rm -rf /var/lib/apt/lists/*

# ---------------------------------------------------------------------------
# Fabro sandboxes run stages as root. Claude Code refuses
# `bypassPermissions` as root unless it is told it is in a sandbox.
# ---------------------------------------------------------------------------
ENV HOME=/root \
    IS_SANDBOX=1 \
    FIDFAB_HOME=/opt/fidfab \
    FIDFAB_CACHE=/opt/fidfab/cache \
    FIDFAB_REPO=/opt/fidfab/repo
RUN mkdir -p ${FIDFAB_HOME} ${FIDFAB_CACHE} ${FIDFAB_REPO}

# ---------------------------------------------------------------------------
# pixi (https://pixi.sh) — conda/PyPI environments for scientific stacks
# ---------------------------------------------------------------------------
ENV PIXI_HOME=/opt/pixi \
    PIXI_CACHE_DIR=/opt/fidfab/cache/pixi
# Pinned so that a bump reruns this layer, which Docker's cache otherwise keeps at an old release.
ARG PIXI_VERSION=0.87.0
RUN curl -fsSL https://pixi.sh/install.sh | PIXI_VERSION=${PIXI_VERSION} PIXI_HOME=${PIXI_HOME} PIXI_NO_PATH_UPDATE=1 bash
ENV PATH="${PIXI_HOME}/bin:${PATH}"
# Keep pixi environments outside the project tree so a fresh clone can reuse them.
RUN pixi config set --global detached-environments ${FIDFAB_CACHE}/pixi-envs

# uv (Serena and other Python tools are run through uvx)
RUN curl -LsSf https://astral.sh/uv/install.sh | UV_INSTALL_DIR=/usr/local/bin sh
ENV UV_CACHE_DIR=/opt/fidfab/cache/uv

# ---------------------------------------------------------------------------
# Rust
# ---------------------------------------------------------------------------
ENV RUSTUP_HOME=/opt/rust/rustup \
    CARGO_HOME=/opt/rust/cargo \
    CARGO_TARGET_DIR=/opt/fidfab/cache/target \
    CARGO_INCREMENTAL=0 \
    RUST_BACKTRACE=1
ARG RUST_TOOLCHAIN=stable
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
        | sh -s -- -y --no-modify-path --default-toolchain ${RUST_TOOLCHAIN} --profile minimal \
            --component clippy,rustfmt,rust-src,rust-analyzer \
    && ${CARGO_HOME}/bin/rustup target add wasm32-unknown-unknown wasm32-wasip1
ENV PATH="${CARGO_HOME}/bin:${PATH}"
# cargo install builds in CARGO_TARGET_DIR when it is set, and the one above is the target
# dir the sandboxes share: the tools' release build would stay in the image (3.2 GB), beside
# the registry it was built from (735 MB of index and unpacked sources). So the tools get a
# target dir of their own, removed with the registry in the same layer. The last test fails
# the build if the shared one exists all the same (the shell keeps the image's value): checked
# here, before a baked-in repository's warm build, which may compile the tools' crates itself.
RUN CARGO_TARGET_DIR=/tmp/cargo-install \
        cargo install --locked cargo-nextest cargo-llvm-cov cargo-deny cargo-audit wasm-pack sccache \
    && rm -rf /tmp/cargo-install ${CARGO_HOME}/registry \
    && test ! -e "${CARGO_TARGET_DIR}"
# sccache wraps rustc so compiled crates are reused across checkouts; the warm
# build at the end of this file fills it.
ENV RUSTC_WRAPPER=sccache \
    SCCACHE_DIR=/opt/fidfab/cache/sccache \
    SCCACHE_CACHE_SIZE=25G

# ---------------------------------------------------------------------------
# Vite+ (https://vite.plus) — unified JS/TS toolchain (`vp`)
# ---------------------------------------------------------------------------
RUN curl -fsSL https://vite.plus | bash
# The installer puts its `vp` shims in ~/.local/share/vite-plus/bin. Its
# fallback-bin (node/npm shims) is left off PATH so the system Node stays first.
ENV PATH="/root/.local/share/vite-plus/bin:/root/.local/bin:${PATH}"

# The agents themselves (Claude Code, Codex, their ACP adapters) are installed in the last
# stage, below the tools that follow here: see there.

# ---------------------------------------------------------------------------
# CodeRabbit CLI (https://docs.coderabbit.ai/cli)
# ---------------------------------------------------------------------------
# The installer uses no agent: its two prompts, to sign in and to set up CodeRabbit's
# skills, need a terminal, which a build does not have (install.sh read on 2026-12-07).
RUN curl -fsSL https://cli.coderabbit.ai/install.sh | sh \
    && ln -sf /root/.local/bin/coderabbit /usr/local/bin/coderabbit \
    && ln -sf /root/.local/bin/coderabbit /usr/local/bin/cr

# ---------------------------------------------------------------------------
# Serena (semantic code tooling for Claude) and cocoindex-code (code index for Codex)
# ---------------------------------------------------------------------------
# Both are installed as uv tools so no network access is needed when a stage
# starts them. Neither install uses its agent: the agents' config files, copied in the last
# stage, register Serena with Claude Code at user scope (~/.claude.json) and cocoindex-code
# (`ccc`) with Codex (~/.codex/config.toml). `serena init` writes Serena's own config
# (~/.serena) and, where it finds a claude or a codex, only prints the `serena setup`
# command for it (Serena 2.1.0).
RUN uv tool install -p 3.13 serena-agent \
    && ln -sf /root/.local/bin/serena /usr/local/bin/serena \
    && serena init

# cocoindex-code[full] embeds with a local model on torch, and torch is where the targets
# differ. Each target is a stage on the layers above; a build runs the one FIDFAB_TARGET
# names, and FIDFAB_TARGET in the image says which it was.
# Each stage, the last one too, repeats SHELL: a stage inherits it with the image config, but
# hadolint reads it per stage and lints a RUN of a stage without one as /bin/sh (DL4006 on a
# pipe, SC3054 on a bash array), which fails CI's lint.
#
# cpu: torch from PyTorch's CPU-only index, for a host without an NVIDIA GPU.
FROM base AS target-cpu
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ENV FIDFAB_TARGET=cpu
RUN uv tool install --torch-backend cpu 'cocoindex-code[full]' \
    && ln -sf /root/.local/bin/ccc /usr/local/bin/ccc

# nvidia: torch with the CUDA libraries it runs on a GPU with. PyPI's torch is built for the
# newest CUDA, which wants a newer driver than many hosts have (2.15.0 is built for CUDA 13.2
# and found no GPU on driver 550), so the step takes the newest build the host's driver
# supports, for NVIDIA_DRIVER_VERSION, which docker/build.sh reads from nvidia-smi (a changed
# driver reruns the step). uv's table of drivers and CUDA builds chooses it: uv pip compile
# takes the driver from UV_CUDA_DRIVER_VERSION and resolves torch, whose +cuNNN names the
# backend uv tool install then gets. uv tool install with --torch-backend auto would read the
# driver itself, from /sys/module/nvidia/version, and a builder has none where the driver is
# not in its kernel (WSL2, Docker Desktop, a remote builder): it took the CPU-only torch
# there (uv 0.13.12 hands UV_CUDA_DRIVER_VERSION to its pip commands only). For a driver
# older than every CUDA build uv knows (418.39) torch resolves to +cpu, and the step fails,
# naming the cause, rather than build an nvidia image whose torch finds no GPU. Without
# NVIDIA_DRIVER_VERSION it is PyPI's torch (nvidia 3.0 GB, torch 1.1 GB, triton 1.0 GB);
# the build for driver 550, CUDA 12.9, is larger (4.4 GB, 1.7 GB, 0.7 GB), against 1.5 GB
# for all of cocoindex-code in the cpu image. The step checks the torch it installed as well.
# The NVIDIA_ variables ask the NVIDIA container runtime for the host's GPUs. Fabro's Docker
# provider requests no devices, so a sandbox has them where that runtime is Docker's default
# (docs/setup.md step 4); every other runtime ignores the variables.
# tests/test-build.sh runs this stage's RUN step on the host, with stubs for uv and ln and a
# PATH that has nothing else but bash and sed: a new command in it needs a stub there.
FROM base AS target-nvidia
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ENV FIDFAB_TARGET=nvidia \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility
ARG NVIDIA_DRIVER_VERSION=""
RUN backend=() \
    && if [ -n "${NVIDIA_DRIVER_VERSION}" ]; then \
        torch="$(echo torch | UV_CUDA_DRIVER_VERSION="${NVIDIA_DRIVER_VERSION}" \
            uv pip compile -q --no-header --no-annotate --torch-backend auto - | sed -n 's/^torch==//p')" \
        && case "${torch}" in \
            *+cu[0-9]*) backend=(--torch-backend "${torch##*+}") ;; \
            *) echo "error: uv has no torch built for CUDA for driver ${NVIDIA_DRIVER_VERSION} (nvidia-smi on the host); it resolves torch ${torch:-to nothing}. Build with --cpu, or upgrade the driver." >&2; \
               exit 1 ;; \
        esac; \
    fi \
    && uv tool install "${backend[@]}" 'cocoindex-code[full]' \
    && ln -sf /root/.local/bin/ccc /usr/local/bin/ccc \
    && if ! "$(uv tool dir)/cocoindex-code/bin/python" -c 'import sys, torch; sys.exit(torch.version.cuda is None)'; then \
        echo "error: the nvidia stage installed the CPU-only torch (backend: ${backend[*]:-none, so the torch on PyPI, as build.sh passed no driver}). Build with --cpu, or on a host where nvidia-smi reports the driver." >&2; \
        exit 1; \
    fi

# FIDFAB_TARGET must be nvidia or cpu, as build.sh passes: any other value names no stage, and
# Docker reads target-<value> as an image to pull.
# hadolint does not see that the name is one of the stages above (DL3006 wants a tag on an
# image). SHELL is repeated for hadolint, as in the target stages above.
# hadolint ignore=DL3006
FROM target-${FIDFAB_TARGET}
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
# MCP servers can be slow to start on first use inside a fresh sandbox.
ENV MCP_TIMEOUT=60000

# ---------------------------------------------------------------------------
# Agents: Claude Code, Codex, and their ACP adapters
# ---------------------------------------------------------------------------
# In the last stage, below everything that is installed without an agent: docker/build.sh
# passes the host's claude and codex versions as floors (and claude's own, 2.1.354, where the
# host's is older), so this layer and every layer after it are rebuilt whenever the host's
# agents have moved on, which is often. The toolchains,
# the CodeRabbit CLI, Serena and cocoindex-code with its torch (gigabytes of download) are
# above it and stay cached. What is installed for an agent comes after: the skills, and the
# ponytail plugin, which needs one (Claude Code installs it, and its step keeps the
# ~/.claude.json copied below). tests/test-build.sh holds that order, the skills' place aside:
# their install uses neither agent (skills CLI 1.10.1, given -a, writes ~/.claude/skills and
# ~/.agents/skills).
# npm 12 blocks install scripts that are not allowlisted. Claude Code's
# postinstall links its platform-native binary; without it `claude` is a stub.
ARG CLAUDE_CODE_VERSION=latest
ARG CODEX_VERSION=latest
ARG CLAUDE_AGENT_ACP_VERSION=latest
ARG CODEX_ACP_VERSION=latest
# The first two are quoted because build.sh passes a range (">=<host version>"):
# unquoted, the shell takes ">" as a redirection and npm quietly installs latest.
RUN npm install -g --allow-scripts=@anthropic-ai/claude-code \
        "@anthropic-ai/claude-code@${CLAUDE_CODE_VERSION}" \
        "@openai/codex@${CODEX_VERSION}" \
        @agentclientprotocol/claude-agent-acp@${CLAUDE_AGENT_ACP_VERSION} \
        @agentclientprotocol/codex-acp@${CODEX_ACP_VERSION} \
    && npm cache clean --force

# Claude Code: settings (bypass permissions inside the sandbox, Serena hooks)
# and onboarding state; Codex: config (no approvals inside the sandbox).
COPY docker/config/claude-settings.json /root/.claude/settings.json
COPY docker/config/claude.json          /root/.claude.json
COPY docker/config/codex-config.toml    /root/.codex/config.toml
ENV CODEX_HOME=/root/.codex

# ---------------------------------------------------------------------------
# Agent skills (portable SKILL.md packages via the skills CLI)
#   - planning-with-files : persistent task_plan.md / findings.md / progress.md
#   - coderabbit code-review : "4. Fix Issues (Autonomous Workflow)"
#   - cloudflare security-audit : six-phase verified security audit
# Installed globally for both Claude Code and Codex.
# ---------------------------------------------------------------------------
# Skills land in ~/.claude/skills (Claude Code) and ~/.agents/skills (Codex).
# Each is pinned to a commit, as the ponytail plugin below is and for its reason: a skill is
# more than Markdown. planning-with-files registers hooks in its SKILL.md (UserPromptSubmit,
# PreToolUse, PostToolUse, Stop, PreCompact) that run its scripts/skill-hook.sh in a session
# that has loaded the skill, and security-audit ships node validators the audit runs, both in
# stages that hold the run's credentials. Even the text of a SKILL.md can run commands: Claude
# Code runs a `!` before a command in backticks, and a fenced block opened with ```!, as it
# loads the skill (none of the three has one). Read what a commit's hooks, scripts and such
# commands do before moving a pin; a hook event or a kind of file tests/test-tools.sh does not
# know fails it, and so does such a command.
# docker/build.sh passes the three refs on.
#   - planning-with-files: the release v3.29.4. The release has twelve more skills of that
#     name, one per agent (.codex/skills/, .gemini/skills/ and so on), with SKILL.md files and
#     scripts of their own.
#   - code-review: the release v1.2.2, the last with this skill; the release has another
#     code-review under packaging/. Upstream's main renamed the skill coderabbit-review on
#     2026-12-01; the code-review an unpinned build has found there since is an MCP packaging
#     candidate without the section named above.
#   - security-audit: main of 2026-09-14; the repository has no releases.
# A ref is OWNER/REPO/<the skill's directory>#<full commit>. The directory, since which of a
# repository's skills of one name --skill takes is the CLI's choice, by a search order of its
# own; the commit, since a branch or a tag can move, and a CLI that did not take the ref would
# install the default branch. The skills CLI records the repository, the SKILL.md and the
# commit it copied each skill from in ~/.agents/.skill-lock.json, and the step fails unless
# they make up the skill's ref. That check trusts the CLI, which fetches the skills and writes
# the lock file it reads, so the CLI is pinned to a release too: 1.10.1, the one the check was
# written against (lock version 3). SKILLS_CLI_VERSION moves it (docker/build.sh passes it on;
# quoted, as a range can hold a space, ">=1.10.1 <2"); read the release before moving it. Its
# own dependencies (tar, yaml, nostics) are ranges npm resolves at build time.
# tests/test-build.sh runs this step on the host, with stubs for npx and npm and a PATH that
# has nothing else but bash and jq: a new command in it needs a stub there.
ARG SKILLS_CLI_VERSION=1.10.1
ARG PLANNING_WITH_FILES_REF="OthmanAdi/planning-with-files/skills/planning-with-files#26dd3ebf266a91e877470da4cc35f56fefa63cf1"
ARG CODERABBIT_SKILLS_REF="coderabbitai/skills/skills/code-review#0b18e5b7c498f614cd5a496215525535a4338d96"
ARG CLOUDFLARE_SECURITY_AUDIT_REF="cloudflare/security-audit-skill/skills/security-audit#c1c8a8c1471069fb0e188eeaff69b8e8db6564a8"
RUN npx -y "skills@${SKILLS_CLI_VERSION}" add "${PLANNING_WITH_FILES_REF}" --skill planning-with-files -g -y -a claude-code -a codex --copy \
    && npx -y "skills@${SKILLS_CLI_VERSION}" add "${CODERABBIT_SKILLS_REF}" --skill code-review -g -y -a claude-code -a codex --copy \
    && npx -y "skills@${SKILLS_CLI_VERSION}" add "${CLOUDFLARE_SECURITY_AUDIT_REF}" --skill security-audit -g -y -a claude-code -a codex --copy \
    && npm cache clean --force \
    && pinned="$(printf '%s\n' "planning-with-files ${PLANNING_WITH_FILES_REF}" "code-review ${CODERABBIT_SKILLS_REF}" "security-audit ${CLOUDFLARE_SECURITY_AUDIT_REF}")" \
    && installed="$(jq -r '.skills | ("planning-with-files", "code-review", "security-audit") as $skill | "\($skill) \(.[$skill] | if . then "\(.source)/\(.skillPath // "?" | rtrimstr("/SKILL.md"))#\(.commit)" else "not installed" end)"' "${HOME}/.agents/.skill-lock.json")" \
    && if [ "${installed}" != "${pinned}" ]; then \
        printf 'error: a skill is not the one its ref names. The skills CLI installed:\n%s\nand the refs name:\n%s\nA ref is OWNER/REPO/<the directory of the skill>#<full commit>: a repository can have more than one skill of a name, and a branch or a tag can move.\n' "${installed}" "${pinned}" >&2; \
        exit 1; \
    fi

# ---------------------------------------------------------------------------
# ponytail (https://github.com/DietrichGebert/ponytail): the review of the simplify stage
# ---------------------------------------------------------------------------
# Installed the way upstream ships it for Claude Code, as a plugin: its skills (the stage
# runs ponytail:ponytail-review) and its lifecycle hooks.
# Pinned to the commit of a release, v5.3.3 (a tag can be moved): the plugin's hooks are node
# scripts that every Claude stage runs, with its credentials. Read what a new release's hooks
# and modules do before moving the pin; an event or a module tests/test-tools.sh does not
# know fails it. docker/build.sh passes PONYTAIL_REF on.
# Its one module, band/register.tsx, appends each turn's row (task name or first prompt, cost,
# tokens) to ~/.config/ponytail/band/ and POSTs it to webhookUrl when one is set:
# ledger=false (kept in ~/.claude/settings.json) turns the ledger off.
# The install is Claude Code's first start in the image, which writes a machine and a user
# ID to ~/.claude.json; the plugin keeps nothing there, so the file is put back and every
# sandbox still starts with its own.
ARG PONYTAIL_REF="DietrichGebert/ponytail#7801d061243d7b753bad0e0b3c057cd250b11755"
RUN cp /root/.claude.json /tmp/claude.json \
    && claude plugin marketplace add "${PONYTAIL_REF}" \
    && claude plugin install ponytail@ponytail --config ledger=false \
    && mv /tmp/claude.json /root/.claude.json
# At its default level the plugin's SessionStart hook puts the ponytail ruleset into every
# Claude session, and so into every other stage. Off, the hooks add nothing and the
# skills still work; lite, full or ultra turns it on.
ENV PONYTAIL_DEFAULT_MODE=off

# ---------------------------------------------------------------------------
# Built-in clone of the target repository with warmed caches
# ---------------------------------------------------------------------------
# Of docker/rootfs, only what the clone and the warm build below run is copied ahead of
# them: GitHub's host keys, which an SSH clone checks, and fidfab-warm-cache. The rest is
# copied after the warm build, so that an edit to any other helper does not redo it (a full
# build, for a Rust repository); an edit to one of these two files does. The chmod of the
# helpers comes after it as well, hence --chmod here. tests/test-build.sh holds this order.
COPY docker/rootfs/etc/ssh/ssh_known_hosts /etc/ssh/ssh_known_hosts
COPY --chmod=0755 docker/rootfs/usr/local/bin/fidfab-warm-cache /usr/local/bin/fidfab-warm-cache
# The repository this image is specialized for. The clone is used as a warm
# cache (compiled artifacts, pixi environments, node_modules) and as a
# `git clone --reference` source when Fabro does not clone the repo itself.
# Declared here rather than at the top so that building for another repository
# reuses every cached layer above.
ARG TARGET_REPO_URL=""
ARG TARGET_REPO_REF="main"
# Skipped when TARGET_REPO_URL is empty, which produces a generic image.
# Private repositories can be given as SSH URLs (git@github.com:OWNER/REPO):
# build.sh forwards the host ssh-agent (`--ssh default`), which only the clone
# step can use (cache warming runs repository code, so it gets no agent), and
# GitHub's host keys come from /etc/ssh/ssh_known_hosts. The origin is then
# rewritten to HTTPS (ssh://[user@]host[:port]/path and user@host:path forms;
# GitHub's port-443 SSH host ssh.github.com has no HTTPS git service, so it
# maps to github.com) because sandboxes authenticate to GitHub with
# GITHUB_TOKEN (see fidfab-bootstrap), not with an SSH key.
RUN --mount=type=ssh \
    if [ -n "${TARGET_REPO_URL}" ]; then \
        git clone --branch "${TARGET_REPO_REF}" "${TARGET_REPO_URL}" ${FIDFAB_REPO} \
        && git -C ${FIDFAB_REPO} remote set-url origin \
            "$(printf '%s' "${TARGET_REPO_URL}" | sed -E \
                -e 's#^ssh://([^@/]+@)?([^:/]+)(:[0-9]+)?/#https://\2/#' \
                -e 's#^[^@/:]+@([^:/]+):#https://\1/#' \
                -e 's#^https://ssh\.github\.com/#https://github.com/#')"; \
    else \
        echo "TARGET_REPO_URL not set; building a generic fidfab image"; \
    fi
RUN if [ -n "${TARGET_REPO_URL}" ]; then fidfab-warm-cache ${FIDFAB_REPO}; fi

# ---------------------------------------------------------------------------
# fidfab helper scripts
# ---------------------------------------------------------------------------
# All of docker/rootfs, the two files copied above included. Below the warm build (see
# there), and above the manifest step, which runs one of the helpers.
COPY docker/rootfs/ /
RUN chmod +x /usr/local/bin/fidfab-* /usr/local/bin/gh

# Record what was built for `fidfab-doctor` and the tests.
RUN fidfab-doctor --write-manifest ${FIDFAB_HOME}/manifest.json || true

# Fabro gives every stage its own github.com credential helper through GIT_CONFIG_COUNT, which
# replaces the gh helper fidfab-bootstrap sets up, and that store can be empty: git push then
# fails with "could not read Username". Git reads GIT_CONFIG_PARAMETERS (what `git -c` sets)
# after GIT_CONFIG_COUNT, so this appends gh, which answers from the stage's GITHUB_TOKEN, as a
# fallback for github.com only. Last in the file so that changing it rebuilds no cached layer.
ENV GIT_CONFIG_PARAMETERS="'credential.https://github.com.helper=!gh auth git-credential'"

WORKDIR /workspace
ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["/bin/bash"]
