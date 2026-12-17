# syntax=docker/dockerfile:1
# fidfab:ngff-zarr — the sandbox image of ngff-zarr's Fabro runs.
#
# The fidfab image (fidfab/docker/Dockerfile) and, on top of it, what a run in this
# repository would otherwise fetch every time: the Node of the Pyodide tests, a clone of the
# repository, the pixi environments of its three packages, the browsers of the TypeScript
# browser tests, and the npm and prek caches. Build it with docker/build.sh, which builds
# the base first; nothing secret is in either image.
ARG BASE_IMAGE=fidfab:ngff-zarr-base
FROM ${BASE_IMAGE}
SHELL ["/bin/bash", "-o", "pipefail", "-c"]

# Node 26, as CI's Pyodide job has it: py/test/pyodide needs Node >= 25 and the base has 22.
# The agents are global npm packages and stay as they are. The Node package brings an older
# npm than the base installed, hence npm again.
ARG NODE_MAJOR=26
RUN curl -fsSL "https://deb.nodesource.com/setup_${NODE_MAJOR}.x" | bash - \
    && apt-get install -y --no-install-recommends nodejs \
    && npm install -g npm@latest \
    && npm cache clean --force \
    && rm -rf /var/lib/apt/lists/*

# The clone fidfab-bootstrap falls back to. The commit is an argument only so that a new
# commit on the branch reruns the layers from here on: docker/build.sh passes what the
# branch points at.
ARG TARGET_REPO_URL=https://github.com/fideus-labs/ngff-zarr.git
ARG TARGET_REPO_REF=main
ARG TARGET_REPO_COMMIT=""
RUN git clone --branch "${TARGET_REPO_REF}" "${TARGET_REPO_URL}" "${FIDFAB_REPO}" \
    && git -C "${FIDFAB_REPO}" log -1 --format='baked %H %s'

# The warm build. Not fidfab-warm-cache, which knows only a repository's root manifests:
# this one keeps its packages in py/, mcp/ and ts/.
# It runs in a copy at /workspace, where Fabro puts a run's checkout: pixi keeps a detached
# environment under the path of its workspace, so a run finds these as its own, and
# `pixi run --as-is`, which installs nothing, has them. (At any other path a run installs
# them anew, from the package caches this fills.) The copy is removed again: Docker would
# hand the content of /workspace to the volume a sandbox mounts there.
# - py: the test, lint and data environments; mcp: dev; ts: its Node and npm's cache
#   (node_modules goes with the copy, `npm ci` in a run reads the cache);
# - the browsers of ts' browser tests with their system libraries, and Chrome, the channel
#   their chromium project names;
# - npm's cache for the Pyodide harness, and the environments of the prek hooks.
RUN git clone --quiet "${FIDFAB_REPO}" /workspace \
    && (cd py && pixi install --frozen -e test -e lint -e data) \
    && (cd mcp && pixi install --frozen -e dev) \
    && (cd ts && pixi install --frozen && npm ci \
        && npx playwright install --with-deps && npx playwright install chrome) \
    && npm --prefix py/test/pyodide ci \
    && pixi run --frozen --manifest-path py/pyproject.toml -e lint prek prepare-hooks \
    && find /workspace -mindepth 1 -delete \
    && rm -rf /var/lib/apt/lists/*

# The manifest fidfab-doctor shows names the baked repository.
RUN fidfab-doctor --write-manifest "${FIDFAB_HOME}/manifest.json" || true
