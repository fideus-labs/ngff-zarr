#!/usr/bin/env bash
# build.sh — build the fidfab sandbox image locally.
#
# Usage:
#   docker/build.sh                                  # generic image (no baked repo)
#   docker/build.sh https://github.com/OWNER/REPO    # image specialized for a target repo
#   docker/build.sh https://github.com/OWNER/REPO main fidfab:ngff-zarr
#   docker/build.sh git@github.com:OWNER/REPO        # private repo over SSH (uses ssh-agent)
#   docker/build.sh --nvidia [REPO [REF [IMAGE]]]    # torch on the host's NVIDIA GPU
#   docker/build.sh --cpu [REPO [REF [IMAGE]]]       # CPU-only torch, 4 to 6 GB smaller
#
# Without --nvidia or --cpu the target follows this host: nvidia when nvidia-smi reports a
# driver, cpu otherwise. An nvidia build ends by saying whether Fabro's sandboxes get the
# GPUs, and what to run when they do not (docs/setup.md step 4, "NVIDIA GPU").
#
# Environment overrides: FIDFAB_IMAGE (default fidfab:latest), UBUNTU_VERSION,
# NODE_MAJOR, PIXI_VERSION, RUST_TOOLCHAIN, CLAUDE_CODE_VERSION, CODEX_VERSION,
# CLAUDE_AGENT_ACP_VERSION, CODEX_ACP_VERSION, SKILLS_CLI_VERSION, PONYTAIL_REF,
# DOCKER_BUILD_EXTRA_ARGS, and the skills' PLANNING_WITH_FILES_REF, CODERABBIT_SKILLS_REF and
# CLOUDFLARE_SECURITY_AUDIT_REF, each OWNER/REPO/<the skill's directory>#<full commit> (the
# build fails on a branch or a tag).
#
# Unless CLAUDE_CODE_VERSION / CODEX_VERSION is set, the image gets a claude / codex at
# least as new as this host's, and a claude of 2.1.354 at least: see the floor step below.
#
# Nothing secret is baked into the image: credentials are injected by Fabro at
# run time from its vault.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

target=""; positional=()
for arg in "$@"; do
  case "$arg" in
    --nvidia|--cpu) target="${arg#--}" ;;
    -*) echo "error: unknown option $arg (the targets are --nvidia and --cpu)" >&2; exit 2 ;;
    *) positional+=("$arg") ;;
  esac
done
set -- "${positional[@]}"
repo_url="${1:-}"
repo_ref="${2:-main}"
image="${3:-${FIDFAB_IMAGE:-fidfab:latest}}"
# A host whose git rewrites this URL (url.<base>.insteadOf, commonly git@github.com: to
# https://github.com/ where GitHub does not know the SSH key) can fetch what the image cannot:
# the rewrite is not in the image. Take the rewritten URL when it is plain HTTPS (no
# credentials in it: build args stay in the image) and reads anonymously, which is all the
# clone step has for it; otherwise keep the given one (a private repository over the
# ssh-agent). The probe runs outside any repository, without git config and without a home
# (libcurl reads ~/.netrc), so no helper, header or netrc of this host answers for it.
if [[ -n "$repo_url" ]]; then
  resolved_url="$(git ls-remote --get-url -- "$repo_url" 2>/dev/null || true)"
  if [[ "$resolved_url" != "$repo_url" && "$resolved_url" =~ ^https://[^/@]+/ ]] \
    && (cd / && env -u GIT_CONFIG_COUNT -u GIT_CONFIG_PARAMETERS -u GIT_DIR -u NETRC HOME=/dev/null \
          GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 GIT_TERMINAL_PROMPT=0 GIT_ASKPASS='' SSH_ASKPASS='' \
          git -c credential.helper= ls-remote -- "$resolved_url" HEAD >/dev/null 2>&1); then
    echo "git config rewrites $repo_url to $resolved_url, which reads without credentials: cloning that"
    repo_url="$resolved_url"
  fi
fi

args=(
  --file "$here/docker/Dockerfile"
  --tag "$image"
  --build-arg "TARGET_REPO_URL=$repo_url"
  --build-arg "TARGET_REPO_REF=$repo_ref"
)
# SSH URLs (git@host:OWNER/REPO, ssh://...) are cloned with the host's
# ssh-agent, which BuildKit exposes to the clone step only.
case "$repo_url" in
  git@*|ssh://*)
    if [[ -z "${SSH_AUTH_SOCK:-}" ]]; then
      echo "error: $repo_url is an SSH URL; start ssh-agent and ssh-add your GitHub key" >&2
      exit 1
    fi
    args+=(--ssh default)
    ;;
esac
# The nvidia target gets a torch built for a CUDA this host's driver supports: the newest
# torch wants a newer driver than many hosts have, and finds no GPU on an older one. The
# driver version is a build arg, so a changed driver reruns that layer. A failing nvidia-smi
# prints its error on stdout, hence the match on a version. --nvidia without a driver warns,
# since nothing else in the output would say that the torch may not reach the GPU.
driver="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | grep -xE '[0-9]+(\.[0-9]+)+' | head -n1 || true)"
if [[ -z "$target" ]]; then
  if [[ -n "$driver" ]]; then target=nvidia; else target=cpu; fi
  echo "nvidia-smi: ${driver:-no driver} on this host, so the image is built for $target (--nvidia or --cpu chooses)"
fi
args+=(--build-arg "FIDFAB_TARGET=$target")
if [[ "$target" == nvidia && -n "$driver" ]]; then
  args+=(--build-arg "NVIDIA_DRIVER_VERSION=$driver")
elif [[ "$target" == nvidia ]]; then
  echo "warning: --nvidia, but nvidia-smi reports no driver: the image gets PyPI's torch, built for the newest CUDA, which finds no GPU on an older driver (build again once nvidia-smi answers)" >&2
fi
# The agent versions default to "latest", which a cached layer freezes at whatever was
# latest when it was built. Passing this host's claude / codex version as a floor reruns
# that layer whenever the host has moved on; npm then installs "latest", or the newest
# release above the floor if "latest" is behind it. claude has a floor of its own, 2.1.354, the
# first that takes `opus` for Opus 5.6 (docs/setup.md): where the host's is older or missing,
# a cached layer with an older claude is rebuilt once.
# shortcut: a host version with no release at or above it on npm (a pre-release, a local build) fails the install; set the *_VERSION variable by hand then.
for pin in claude:CLAUDE_CODE_VERSION:2.1.354 codex:CODEX_VERSION:; do
  IFS=: read -r cli var own <<<"$pin"
  [[ -z "${!var:-}" ]] || continue
  host_version="$("$cli" --version 2>/dev/null | grep -oE '[0-9]+\.[0-9]+\.[0-9]+[^ ]*' | head -n1 || true)"
  floor="$(printf '%s\n' "$own" "$host_version" | sort -V | tail -n1)"
  if [[ -n "$floor" ]]; then
    echo "$cli: this host has ${host_version:-none}, so the image gets at least $floor"
    printf -v "$var" '>=%s' "$floor"
  fi
done
for var in UBUNTU_VERSION NODE_MAJOR PIXI_VERSION RUST_TOOLCHAIN CLAUDE_CODE_VERSION CODEX_VERSION CLAUDE_AGENT_ACP_VERSION CODEX_ACP_VERSION \
  SKILLS_CLI_VERSION PLANNING_WITH_FILES_REF CODERABBIT_SKILLS_REF CLOUDFLARE_SECURITY_AUDIT_REF PONYTAIL_REF; do
  if [[ -n "${!var:-}" ]]; then args+=(--build-arg "$var=${!var}"); fi
done
# shellcheck disable=SC2206
extra=(${DOCKER_BUILD_EXTRA_ARGS:-})

echo "Building $image ($target)${repo_url:+ for $repo_url@$repo_ref}"
DOCKER_BUILDKIT=1 docker build "${args[@]}" "${extra[@]}" "$here"
echo
echo "Built $image. Verify with: tests/test-image.sh $image"
# Fabro's Docker provider cannot ask Docker for a GPU: a sandbox has one only where the
# NVIDIA runtime, which the nvidia image asks for all GPUs, is Docker's default. Where that
# runtime cannot hand one over, Docker creates no container of the image at all.
if [[ "$target" == nvidia ]]; then
  default_runtime="$(docker info -f '{{.DefaultRuntime}}' 2>/dev/null || true)"
  if [[ "$default_runtime" == nvidia && -n "$driver" ]]; then
    echo "GPU: Fabro sandboxes of this image get this host's GPUs (Docker's default runtime is nvidia)."
  elif [[ "$default_runtime" == nvidia ]]; then
    cat <<EOF
GPU: Docker's default runtime is nvidia, but nvidia-smi reports no driver on this host. While
that runtime cannot hand over a GPU (a driver upgraded without a reboot, or no GPU at all),
Docker cannot create a container of this image, which asks for every GPU: no Fabro sandbox of
this image starts. Once nvidia-smi answers (reboot), build again for the driver; until then
build with --cpu. See docs/setup.md, step 4, "NVIDIA GPU".
EOF
  else
    cat <<EOF
GPU: Fabro sandboxes of this image will NOT see this host's GPUs yet, and run on the CPU.
Fabro cannot ask Docker for a GPU, so the NVIDIA runtime has to be Docker's default runtime,
which is ${default_runtime:-unknown} here. Make it the default once, between runs (restarting Docker stops
running sandboxes). On Docker Engine for Linux, with the NVIDIA Container Toolkit:
  sudo nvidia-ctk runtime configure --runtime=docker --set-as-default
  sudo systemctl restart docker
Then this lists the GPU: docker run --rm $image nvidia-smi
Docker Desktop's daemon does not take these commands: build with --cpu there.
See docs/setup.md, step 4, "NVIDIA GPU".
EOF
  fi
fi
