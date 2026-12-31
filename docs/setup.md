# Setup

How to set up a workstation to run fidfab workflows. The prerequisites are listed in the
[README](../README.md).

## Guided setup

```bash
git clone https://github.com/fideus-labs/fidfab.git
cd fidfab
scripts/setup.sh            # all steps, interactive
scripts/setup.sh litellm    # or one step at a time
```

The script does not create or start the LiteLLM proxy, which needs your Google Cloud project
and service-account key. Run the `scripts/litellm-proxy.sh` commands from step 2 below before
the guided setup (or rerun `scripts/setup.sh litellm` afterward); otherwise the `litellm` step
only reports the proxy as missing and its model tests fail.

The steps below are what the script does, if you prefer to run them yourself.

## 1. Install Fabro and upgrade to the latest pre-release

```bash
curl -fsSL https://fabro.sh/install.sh | bash
export PATH="$HOME/.fabro/bin:$PATH"
fabro upgrade --prerelease
fabro install --non-interactive --skip-llm --github-strategy token \
  --github-username "$(gh api user --jq .login)"   # GitHub token from gh, no LLM provider yet
fabro server start
```

The installer and the `--prerelease` upgrade channel are documented in the
[Fabro quick start](https://docs.fabro.sh/getting-started/quick-start). CI validates the
workflows with the release `.github/fabro-version` names, which a weekly job moves to the newest
one that validates ([testing.md](testing.md#the-fabro-release-ci-uses)); to run that release,
`fabro upgrade --version "$(cut -d' ' -f1 .github/fabro-version)"`. The scripted flags are
hidden from `fabro install --help`. The interactive wizard (`fabro install`) works too: answer No
to `Configure LLM providers now?`. When `codex` is on PATH it otherwise asks
`OpenAI (Codex) detected. Set up OpenAI with device code login?`, which stores a
ChatGPT-subscription credential that Fabro routes through the Codex backend
(`chatgpt.com/backend-api/codex`). fidfab does not use Fabro's OpenAI provider: native nodes run
on Gemini through LiteLLM (next step) and the Codex stages authenticate with `CODEX_AUTH_JSON_B64`
(step 5).

That GitHub token is your `gh` login, with `repo` scope on every repository you can reach, and
every agent in every run can use it; the `permissions` table in `workflow.toml` does not limit
it. Switch Fabro to a GitHub App, which gives each run a one-hour token limited to its
repository and the workflow's permissions: `scripts/setup.sh github-app`, then the steps it
prints ([github-token.md](github-token.md)). It registers a new App, or takes one the
organization already has.

`scripts/setup.sh author` then makes run commits carry your own identity instead of the GitHub
token's login (or the App's bot) and noreply address: it appends
[`[run.git.author]`](https://docs.fabro.sh/administration/server-configuration#run-git-author-section)
with `git config user.name` and `user.email` to `~/.fabro/settings.toml` and restarts the server.
Fabro injects them as `GIT_AUTHOR_*` and `GIT_COMMITTER_*` into every run. An existing block is
kept, without a restart; the step warns when it no longer matches `git config`. `fabro run` then
warns that `settings.toml` contains `run`: keep the block ([limitations.md](limitations.md)).

```toml
[run.git.author]
name = "Your Name"
email = "you@example.com"
```

## 2. Gemini on Vertex AI through LiteLLM

Fabro's native nodes call Gemini on Vertex AI through a local
[LiteLLM](https://docs.litellm.ai/) proxy, using Fabro's built-in
[LiteLLM provider](https://docs.fabro.sh/integrations/litellm). Create the Google Cloud project,
the least-privilege service account, and its key first
([vertex-ai-litellm.md](vertex-ai-litellm.md)), then:

```bash
scripts/litellm-proxy.sh init PROJECT_ID   # ~/.config/fidfab-litellm/proxy.env with a new master key
scripts/litellm-proxy.sh start             # pinned LiteLLM image on 127.0.0.1:4000
scripts/litellm-proxy.sh test              # one request to each model
scripts/setup.sh litellm                   # Fabro provider block, LITELLM_API_KEY, model tests
```

`scripts/litellm-proxy.sh test` exits nonzero if either model fails. Fix a Gemini 3.8 Flash
failure before you continue. If only Gemini 4 Neon fails (for example, the project has no
access to it), you can continue: Neon only reviews in place of Codex when Codex is down, and
the preflight of each run records whether it answers.

The step adds `[llm.providers.litellm]` with the models `vertex-gemini-3.8-flash` and
`vertex-gemini-4-neon` to `~/.fabro/settings.toml`, stores the proxy master key as the
`LITELLM_API_KEY` vault secret, restarts the server, and runs
`fabro model test --model <id> --tools` for both. The workflows choose Gemini 3.8 Flash in their
`workflow.toml` `[run.model]`. Gemini 4 Neon is selected on the nodes that use it, with
`provider="litellm", model="vertex-gemini-4-neon"`
([Fabro stylesheets and node attributes](https://docs.fabro.sh/workflows/stylesheets)): the
preflight's check that it answers, and the review and roadmap critique it does in place of
Codex when Codex is down. They are the only Fabro-native nodes. The Fabro server also calls
Gemini 3.8 Flash, the
provider's `small_default` model, for metadata such as generated run titles
([Fabro models](https://docs.fabro.sh/core-concepts/models)), so keep the proxy running. The
Claude Code and Codex stages use your subscriptions.

## 3. Brave Search

```bash
fabro secret set BRAVE_SEARCH_API_KEY
```

Fabro's `web_search` tool uses Brave whenever this key is in the server vault; it is not read
from the environment ([Fabro Brave Search integration](https://docs.fabro.sh/integrations/brave-search)).

## 4. Build the sandbox image

```bash
docker/build.sh                                      # generic image
docker/build.sh https://github.com/OWNER/REPO main   # with a baked-in clone and warm caches
docker/build.sh git@github.com:OWNER/REPO main       # private repo, cloned with your ssh-agent
docker/build.sh --cpu                                # or --nvidia: the target, whatever this host has (see NVIDIA GPU)
```

The image starts from `ubuntu:26.04` and installs, in this order:
[pixi](https://pixi.sh) (environments detached under `/opt/fidfab/cache/pixi-envs`),
Rust via rustup with `cargo-nextest`, `cargo-llvm-cov`, `cargo-deny`, `cargo-audit`,
`wasm-pack` and [sccache](https://github.com/mozilla/sccache) as `RUSTC_WRAPPER` (25 GB local
cache under `/opt/fidfab/cache/sccache`), [Vite+](https://vite.plus), Node 22, Claude Code,
Codex, the
[Claude Code ACP adapter](https://github.com/agentclientprotocol/claude-agent-acp) and the
[Codex ACP adapter](https://github.com/agentclientprotocol/codex-acp), the
[CodeRabbit CLI](https://docs.coderabbit.ai/cli/overview), [Serena](https://github.com/oraios/serena)
wired into Claude Code as an MCP server, [cocoindex-code](https://github.com/cocoindex-io/cocoindex-code)
wired into Codex as an MCP server, the planning-with-files, CodeRabbit code-review and
Cloudflare security-audit skills for both agents, and the
[ponytail](https://github.com/DietrichGebert/ponytail) plugin for Claude Code. The `gh` and
`docker` CLIs are present for the PR stages.

Of these the image pins the Ubuntu release, Node's major version, the pixi release
(`PIXI_VERSION` in the Dockerfile), the commit of each skill and of the ponytail plugin, and
the release of the skills CLI that installs the skills (1.10.1).
Everything else is the latest when its layer is built: the apt packages, uv, the stable
Rust toolchain and the cargo tools, Vite+, npm, the agents and their ACP adapters, the
CodeRabbit CLI, Serena and cocoindex-code. Of those,
`build.sh` passes on a version for the Rust toolchain, the agents, the adapters and the skills
CLI (`RUST_TOOLCHAIN`, `CLAUDE_CODE_VERSION`, `CODEX_VERSION`, `CLAUDE_AGENT_ACP_VERSION`,
`CODEX_ACP_VERSION`, `SKILLS_CLI_VERSION`), and another Ubuntu, Node major or pixi release with
`UBUNTU_VERSION`, `NODE_MAJOR` and `PIXI_VERSION`; the rest have no override.

A skill is more than Markdown. planning-with-files registers hooks, in its `SKILL.md`, that
run its `scripts/skill-hook.sh` in a session that has loaded the skill, and security-audit
brings node validators that the audit runs, both with the run's credentials. Even the text of
a `SKILL.md` can run commands: Claude Code runs a command written as `` !`cmd` `` or in a
fenced block opened with ```` ```! ```` as it loads the skill (none of the three has one). So
each skill is pinned to a commit (`PLANNING_WITH_FILES_REF`, `CODERABBIT_SKILLS_REF` and
`CLOUDFLARE_SECURITY_AUDIT_REF` in the Dockerfile): planning-with-files to its release 3.29.4,
code-review to CodeRabbit's release 1.2.2, the last with the skill the CodeRabbit stage
follows (upstream has renamed it since), and security-audit to a commit of `main`, which has
no releases. `build.sh` passes an override on
(`PLANNING_WITH_FILES_REF='OthmanAdi/planning-with-files/skills/planning-with-files#<commit>'`).
The build fails unless each ref names the skill's directory and a full commit and the skills
CLI installed from them: a branch or a tag can move, and a repository can hold more than one
skill of a name (planning-with-files has one for each agent, with hooks and scripts of their
own). The build reads that from the lock file the skills CLI keeps for itself, and so trusts
the CLI: it is pinned to release 1.10.1, which the check was written against, and
`SKILLS_CLI_VERSION` moves it (a later release may change the file and fail the build). Read what a commit's hooks, scripts and such
commands do before you move a pin: `tests/test-tools.sh` fails on a hook event or a kind of
file it does not know, and on any such command. `fidfab-doctor` shows the commits an image
carries.

The ponytail plugin brings its skills and its lifecycle hooks. The simplify stage runs one of
the skills, `ponytail-review`. The hooks would put ponytail's ruleset into every Claude Code
session, so the image sets ponytail's level to off (`PONYTAIL_DEFAULT_MODE=off`): no stage is
given the ruleset. The skills stay on offer in every Claude Code session, like the other
skills in the image. Its task-board module would write each turn's prompt and cost to
`~/.config/ponytail/band/`, so the image installs it with `ledger=false` and sets no webhook.
The hooks and the module are code that every Claude Code stage runs, so the plugin is
pinned to the commit of a release, 5.3.3 (`PONYTAIL_REF` in the Dockerfile); `build.sh` passes
an override on (`PONYTAIL_REF='DietrichGebert/ponytail#<tag or commit>'`), and
`fidfab-doctor` shows the version and commit an image carries.

The image is built for one of two targets, `nvidia` or `cpu`: see [NVIDIA GPU](#nvidia-gpu)
below. `build.sh` picks the one this host calls for unless `--nvidia` or `--cpu` names it.

Claude Code and Codex default to `latest`, which Docker's layer cache freezes at whatever was
latest when the layer was built. So `build.sh` passes the version of `claude` and `codex` on
your machine as a floor (`>=2.1.400`): the layer is rebuilt whenever your version changes, and
the image gets `latest`, never anything older than what you run locally. `claude` has a floor
of its own as well, 2.1.354, the first that takes `opus` for Opus 5.6: where yours is older or
missing, the build passes that one, so a layer cached with an older `claude` is rebuilt once
(see [Claude Code ACP](#5-agent-credentials-fabro-vault)). Setting
`CLAUDE_CODE_VERSION` or `CODEX_VERSION` yourself turns this off for that agent. The layers
after the agents are rebuilt with them: the skills, the ponytail plugin, and the clone and
warm build of a baked-in repository. The toolchains, the CodeRabbit CLI, Serena and
cocoindex-code are installed before the agents and stay cached. The last three are not pinned,
so they keep the version of the build that first ran their layers, however far the agents move
on; `DOCKER_BUILD_EXTRA_ARGS=--no-cache docker/build.sh` rebuilds every layer with the newest
of each (the Rust tools are compiled again too).

With a repository URL, the build clones it to `/opt/fidfab/repo`, pre-builds its pixi and
Cargo dependencies (a Rust repository is built through sccache, so its cache is warm), and
`fidfab-bootstrap` reuses those caches in every run. Nothing secret is baked into the image.
The helpers under `docker/rootfs/` are copied in after the warm build, so an edit to one
rebuilds only the last layers. The two files the clone and the warm build use,
`etc/ssh/ssh_known_hosts` and `fidfab-warm-cache`, are copied before them, and an edit to
either redoes both. A new `claude` or `codex` on your machine redoes them as well, and the warm
build is the longest step of that rebuild (a full build, for a Rust repository): the clone and
the warm build stand below the agents so that building for another repository reuses the
agents, the skills and the plugin, and an agent bump refreshes the baked clone.

The Rust tools are compiled from source in a target dir the build removes, with the Cargo
registry they were built from: `/opt/fidfab/cache/target`, the target dir every run shares,
holds only what the warm build and the runs compile.

Private repositories can be given as SSH URLs. `build.sh` then forwards your ssh-agent to the
clone step only (`docker build --ssh default`), so `ssh-add` your GitHub key first; the key never
reaches an image layer. GitHub's host keys, for `github.com` and the port-443 endpoint
`ssh.github.com`, are pinned in `docker/rootfs/etc/ssh/ssh_known_hosts`. The baked clone's
`origin` is rewritten to HTTPS on `github.com`, because sandboxes authenticate to GitHub with
Fabro's `GITHUB_TOKEN` rather than an SSH key.

If your git config rewrites the URL you give (`url.<base>.insteadOf`, commonly `git@github.com:`
to `https://github.com/`), `build.sh` clones the rewritten URL when it is plain HTTPS and reads without
credentials, as a public repository does, and keeps the SSH URL and your ssh-agent otherwise.

### NVIDIA GPU

The two targets differ in the torch that cocoindex-code embeds with:

| Target | torch under cocoindex-code | cocoindex-code in the image | For |
| ------ | -------------------------- | --------------------------- | --- |
| `nvidia` | built for CUDA, with the CUDA libraries | 5.8 to 7.4 GB, by the CUDA the driver takes | a host with an NVIDIA GPU, which sandboxes then use |
| `cpu` | PyTorch's CPU-only build | 1.5 GB | any host |

`build.sh` takes the target as `--nvidia` or `--cpu`, anywhere among its arguments. Without
one it asks `nvidia-smi`, builds `nvidia` where that reports a driver and `cpu` where it does
not, and prints which and why. `fidfab-doctor` shows the target of an image.

A sandbox uses the GPU when all three of these hold:

1. **The host has the NVIDIA driver and the
   [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html):**
   `nvidia-smi` and `nvidia-ctk --version` both answer. Use toolkit 1.17.8 or newer and keep
   the driver patched: a sandbox of an nvidia image runs agent and repository code, with
   permissions bypassed, behind the toolkit's container hook and with the host's GPU driver
   (`/dev/nvidia*` and its libraries), and older toolkits had container escapes
   (CVE-2024-0132, CVE-2025-23266). A `--cpu` image gives sandboxes no such access.
2. **The toolkit's runtime is Docker's default runtime.** Fabro cannot ask Docker for a GPU:
   its Docker provider has no setting for a runtime or for devices, so what `--gpus all` does
   for `docker run` is not open to a run. Under the NVIDIA runtime the image does the asking,
   so make that runtime the default, once:

   ```bash
   sudo nvidia-ctk runtime configure --runtime=docker --set-as-default
   sudo systemctl restart docker            # stops running sandboxes: do it between runs
   docker info -f '{{.DefaultRuntime}}'     # prints: nvidia
   ```

   These commands are for Docker Engine on Linux, one installed in a WSL2 distribution
   included. Docker Desktop runs its daemon in a VM of its own: the daemon does not read the
   distribution's `/etc/docker/daemon.json`, and `systemctl` there does not restart it. So
   under Windows WSL with Docker Desktop, where `nvidia-smi` answers in the distribution and
   `build.sh` picks `nvidia`, they change nothing. Docker Desktop keeps its daemon settings
   under Settings > Docker Engine; a default runtime set there has not been tried with fidfab.
   Until it has, build with `--cpu` there: the sandboxes run on the CPU in either image, and
   the cpu image is 4 to 6 GB smaller.

   The NVIDIA runtime acts as Docker's own for an image that does not ask it for a GPU, the
   cpu image among them. An image that sets `NVIDIA_VISIBLE_DEVICES` does ask: NVIDIA's CUDA
   base images, and images built on them, set it to `all`, so their containers on this host
   get every GPU without `--gpus`, and fail to start while the runtime cannot hand one over
   (see below). Look for the variable in the images you run here before you make the change:
   `docker image inspect -f '{{.Config.Env}}' IMAGE`.
3. **The environment's image is an nvidia build.** It sets `NVIDIA_VISIBLE_DEVICES=all`, which
   asks that runtime for every GPU of the host.

An nvidia build ends by telling you which case you are in: that Fabro's sandboxes get the
GPUs, or, when Docker's default runtime is another, that they will not see them yet, with
the commands of step 2, or, when it is `nvidia` but `nvidia-smi` reports no driver, that no
sandbox of the image may start (see below). To check an image yourself:

```bash
docker run --rm fidfab:latest nvidia-smi   # lists the GPU; fails while step 2 or 3 is missing
tests/test-image.sh fidfab:latest tools    # an nvidia image: torch reaches the GPU
```

Where one of the three is missing nothing fails: the sandbox has no GPU and the nvidia image
works on the CPU. What does fail is the NVIDIA runtime as the default with a GPU it cannot
hand over, such as a driver upgraded without a reboot (`nvidia-smi` then fails on the host
too): Docker cannot create the container of an image that asks for a GPU, so no run of the
nvidia image starts its sandbox. Reboot, or build with `--cpu` until you can.

The image's torch has to fit the host's driver. A torch built for a newer CUDA than the
driver supports finds no GPU, and the newest torch wants a recent driver (2.15.0, built for
CUDA 13.2, finds none on driver 550). So `build.sh` passes the driver version `nvidia-smi`
reports to the build, and the image gets the newest torch build that driver runs, whether or
not the builder can see the driver (under WSL2 or Docker Desktop it cannot). An image
keeps working on a newer driver; build again after a downgrade, or for the newer torch an
upgraded driver allows (the layer is rebuilt when the driver version changes). A driver older
than every CUDA build uv knows (418.39 is one) would get the CPU-only torch, so there the
nvidia build fails, saying so: build with `--cpu`, or upgrade the driver.
With `--nvidia` on a host without a driver the image gets PyPI's torch, for the newest CUDA,
and the build warns that it may find no GPU.

## 5. Agent credentials (Fabro vault)

Secrets live in the Fabro server vault and are injected into the sandbox as environment
variables by `[run.environment.env]` in each `workflow.toml`
([run configuration](https://docs.fabro.sh/execution/run-configuration)).

**Claude Code ACP**

```bash
claude setup-token                       # on the host, logs in with your Claude subscription
fabro secret set CLAUDE_CODE_OAUTH_TOKEN # paste the sk-ant-oat… token
```

`claude-agent-acp` honors Claude Code's environment, so the token and `ANTHROPIC_MODEL`
select the account and model. Every Claude stage passes the `opus` alias, which Claude Code
takes for the latest Opus it knows; set `FIDFAB_MODEL_OPUS` in `[run.environment.env]` to pin an exact
model ID. The Claude Code that resolves it is the image's `claude`, which `fidfab-claude-acp`
hands the adapter in place of the CLI the adapter brings: that one lags, and on 2026-12-22 took
`opus` for Opus 5.5 where the image's took it for Opus 5.6. So the stages follow the floor of
the build step above. A `claude` older than the adapter takes (its `minimumClaudeCodeVersion`,
2.1.327 for adapter 0.119.0; 2.1.328 for one that names none, such as a `CLAUDE_AGENT_ACP_VERSION`
of 0.118.1 or older), which only a `CLAUDE_CODE_VERSION` set by hand puts in the image, is not
handed over: the adapter runs its own, and the wrapper says so on stderr. An image built
before 2026-12-22, whose wrapper lets the adapter run its own CLI, or with a `claude` older than
2.1.354 (the first that knows Opus 5.6) runs them on an older Opus until it is built again
(`tests/test-image.sh fidfab:latest claude-acp` prints the Opus the session's `claude` takes
`opus` for, and fails when the session does not run the image's `claude`; `docker/build.sh`
holds the image's `claude` at 2.1.354 or newer unless `CLAUDE_CODE_VERSION` is set), or until
`FIDFAB_MODEL_OPUS` pins the ID. That Opus is the one asked, not always the one that answers:
where the API refuses it (an account without it), Claude Code goes on to an older Opus and the
stage succeeds. With `CLAUDE_CODE_OAUTH_TOKEN` set, the same test prints the model that answered
and fails when another Opus did.
The planning, implementation and review stages that ran on `fable` moved to `opus`
on 2026-12-22: `fable` is no alias of the wrapper any more, and `FIDFAB_MODEL_FABLE` is ignored
with a warning. Workflows name aliases only (`tests/check-model-aliases.sh` rejects literal IDs); the
Codex `astra` alias is pinned the same way with `FIDFAB_MODEL_ASTRA` (default
`gpt-6.3-astra`). The former `luna` and `terra` aliases were replaced by `astra`: `--model luna`
and `--model terra` now fail with exit 64, and `FIDFAB_MODEL_LUNA` and `FIDFAB_MODEL_TERRA` are
ignored with a warning.

**OpenAI Codex ACP**

```bash
CODEX_HOME=~/.codex-fabro scripts/setup.sh --replace codex   # a ChatGPT login of Fabro's own (device code)
# by hand: CODEX_HOME=~/.codex-fabro codex login --device-auth
#          base64 -w0 ~/.codex-fabro/auth.json | fabro secret set --value-stdin CODEX_AUTH_JSON_B64
# or with an API key:
printf '{"OPENAI_API_KEY":"sk-…"}' | base64 -w0 | fabro secret set --value-stdin CODEX_AUTH_JSON_B64
```

`fidfab-bootstrap` writes this to `$CODEX_HOME/auth.json` inside the sandbox; `codex-acp`
reads the same auth store as the Codex CLI ([codex-acp](https://github.com/agentclientprotocol/codex-acp)).
After `fabro fork`, whose sandbox is new, `fidfab-codex-acp` writes it again when it is missing.
A ChatGPT login renews its tokens, and a renewal voids every other copy: give Fabro a login of
its own (`CODEX_HOME=~/.codex-fabro` above), not a copy of the one Codex uses on the host. When
the sandbox's Codex says "Your access token could not be refreshed", the copy in `~/.codex-fabro` is void too, and
`scripts/setup.sh codex` would store it again: log out of it first, so that setup logs in afresh,

```bash
CODEX_HOME=~/.codex-fabro codex logout
CODEX_HOME=~/.codex-fabro scripts/setup.sh --replace codex   # a fresh device login, stored over the void secret
```

then start a new run or fork the stopped one: a run keeps the secrets it started with. Fabro
authenticates an ACP agent that advertises a sign-in method, by API key only; signed in through
`auth.json`, `fidfab-codex-acp` advertises none, as Claude's adapter does.
Subscription tokens rotate, so re-run this step if Codex stages stop authenticating.

**CodeRabbit CLI**

```bash
fabro secret set CODERABBIT_API_KEY      # agentic API key from the CodeRabbit dashboard
```

The sandbox runs `coderabbit auth login --api-key …` and then `coderabbit review --agent --base <branch>`
([CodeRabbit headless integration](https://docs.coderabbit.ai/cli/headless-cli-integration)).
`fidfab-coderabbit available` logs in again when the sandbox is not logged in, as after `fabro fork`.
Set `CODERABBIT_REGION=eu` in `[run.environment.env]` for EU accounts.

## 6. Verify the image

```bash
tests/test-image.sh                      # tools, coderabbit, claude-acp, codex-acp
CLAUDE_CODE_OAUTH_TOKEN=… CODEX_AUTH_JSON_B64=… CODERABBIT_API_KEY=… tests/test-image.sh
```

Without credentials the tests check installation and the ACP `initialize` handshake. With
credentials they run an authenticated `session/prompt` round-trip against each agent and
`coderabbit auth status`. If the image was built with `UBUNTU_VERSION=…`, run the tests with
the same variable set so the release check expects that version (release number or codename).
An nvidia image is run under Docker's NVIDIA runtime where the host has it and `nvidia-smi -L`
lists a GPU, and the tools test then fails unless torch reaches the GPU
([NVIDIA GPU](#nvidia-gpu)); on a host without a GPU it is tested on the CPU, under Docker's
default runtime, unless that is the NVIDIA runtime: then Docker cannot create the container,
as it cannot create a sandbox of the image there, and the test fails.

## 7. Register the environment and run the doctor

The workflows select the server-managed environment `fidfab` (`[run.environment] id` in each
`workflow.toml`). Fabro reads `[environments.*]` tables only from the server's
`~/.fabro/settings.toml`, never from a workflow, so this step is required:
`scripts/setup.sh environment` appends the table below and restarts the server, which moves it
into its persisted environment catalog (the block then disappears from `settings.toml`, and the
server keeps a backup of each in `~/.fabro`). A re-run that finds `fidfab` with the same image in
the catalog, which it reads with `sqlite3`, does neither; without `sqlite3` it appends and
restarts again.

```toml
[environments.fidfab]
provider = "docker"

[environments.fidfab.image]
docker = "fidfab:latest"
```

Each run then has to select it with `--environment fidfab` (see [Running workflows](workflows.md#running-workflows)). Without
both, Fabro silently falls back to its `default` environment (`buildpack-deps:noble`) and the
first stage fails with `fidfab-bootstrap: command not found`.

```bash
fabro doctor
```

Expect green for the local server, LLM provider (litellm), GitHub token, Docker sandbox, and
Web Search (`brave: configured and reachable`).

## 8. Read what a run publishes on its pull request

A run publishes two pull request artifacts: the review records
([workflows.md](workflows.md#the-review-records)) and the change summary for the reviewers
([pr-summary.md](pr-summary.md)). They are a public preview of GitHub's: to see a pull
request's **Artifacts** tab, enable **Pull Request Artifacts** under **Feature preview** in
the menu of your profile picture. The change summary needs nothing else set up. Its helper is
part of the image, so rebuild the image after updating fidfab (step 4), and it runs a
repository's own measurements only in a run started with `-I summary_evidence=true`
([evidence producers](pr-summary.md#evidence-producers)).
