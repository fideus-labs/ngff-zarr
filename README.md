<p align="center">
  <img src="docs/fidfab-logo.png" alt="fidfab" width="360" />
</p>

<p align="center">
  <a href="https://github.com/fideus-labs/fidfab/actions/workflows/ci.yml"><img src="https://github.com/fideus-labs/fidfab/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="https://github.com/fideus-labs/fidfab/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="license" /></a>
</p>

<p align="center">
  <a href="https://fabro.sh">Fabro</a> workflows, reusable workflow components, and a locally
  built Docker sandbox for human-driven, aligned agentic development of scientific software,
  turning a goal into a planned, verified, and reviewed pull request.
</p>

<p align="center">
  Everything runs on your workstation: a local Fabro server, local Docker containers, and
  leading models through your own Claude Code and Codex subscriptions over the
  <a href="https://agentclientprotocol.com">Agent Client Protocol</a>.
</p>

<p align="center">
  fidfab is the enlightened computational science factory for expert research software engineers.
</p>

## ✨ Features

- 🧭 **Understanding** -- plans and roadmaps you read and approve at a human gate, as many
  rounds as needed, before code is written.
- 🔬 **Verification** -- a coverage check, a ponytail review, Codex, Claude and CodeRabbit
  reviews, a security review and a personal-data audit run over the diff; the findings of
  each review are verified and addressed, with a Markdown record of the approach taken per
  finding. The Codex, Claude and CodeRabbit reviews run again, up to five passes, while the
  findings of a pass still changed the code.
- 📌 **Reproducibility** -- an Ubuntu 26.04 image with pixi and Rust toolchains, built on
  your machine: the skills and the plugin in it are pinned to a commit and the skills'
  installer to a release, the tools and agents are the latest at build time ([what you can pin](docs/setup.md#4-build-the-sandbox-image));
  every step is recorded in the Fabro run log.
- 🏠 **Local-first** -- a local Fabro server and local Docker containers; compilation and
  tests use the full local machine.
- 🔑 **Your own subscriptions** -- Claude Code and Codex run over ACP on your subscriptions;
  secrets live in the Fabro vault, and nothing secret is baked into the image.
- 🛡️ **Untrusted review comments** -- by default you screen each round of pull request review
  comments before an agent reads them, and approve the replies before they are posted.
- 🚦 **PR stewardship** -- a loop addresses review threads, rebases on conflicts and fixes
  failing CI until the pull request is quiet and green, woken by pull request events where
  GitHub offers them and hourly where not. A `steward-in-progress` label marks the pull
  request from its opening until the history is rewritten.
- 🗺️ **Change summaries** -- each pull request gets a summary for its reviewers: what changed
  and why, a diagram of how the flow changes, a code tour, and a verification table whose
  statuses come from collected evidence, for the two commits it names. Published as a pull
  request artifact with a section in the description, and kept with the branch as it moves
  ([docs/pr-summary.md](docs/pr-summary.md)).
- 🧹 **Logical commit history** -- the per-stage checkpoints are rewritten into logically
  related commits with meaningful messages, without changing the code.
- 🧱 **Reusable components** -- each stage is a Fabro subgraph you can import into your own
  workflows.

## 🧩 Workflows

| Workflow | Start | Human gates | Output |
|---|---|---|---|
| `small` | One-shot prompt | the preflight's, only when a wall is down; none other before implementation; steward review screening and reply approval | Branch, verified diff, PR, stewarded to green |
| `medium` | `task_plan.md` / `findings.md` / `progress.md` via the [planning-with-files](https://github.com/OthmanAdi/planning-with-files) skill | the preflight's, only when a wall is down; plan approval loop; steward review screening and reply approval | Plan files committed with the implementation, PR |
| `large` | Research-backed roadmap drafted interactively with Claude opus, critiqued by Codex astra (Gemini in its place when Codex fails; both failing stop at a gate) | the preflight's, only when a wall is down; draft approval, final approval; steward review screening and reply approval | `docs/roadmap/**.md` work items with implementation plans and acceptance criteria, each sized for `medium`; PR |
| `verify` | Existing branch | the preflight's, only when a wall is down; steward review screening and reply approval | Verification pipeline only, PR and steward |

The steward gates are on by default and only appear when a PR has review threads awaiting a
reply; `-I steward_gate=false` turns them off for private repositories, and
`-I steward_auto=app/coderabbitai` for the threads of the reviewers it names
([what that trusts](docs/workflows.md#approved-reviewers)). One more gate appears with either
setting, when the branch holds a workflow file GitHub refuses from the run's token
([Workflow files GitHub refuses](docs/workflows.md#workflow-files-github-refuses)).

<p align="center">
  <img src="docs/graphs/medium.svg" alt="fidfab medium workflow graph" width="320">
</p>

Graphs: [small](docs/graphs/small.svg) · [medium](docs/graphs/medium.svg) ·
[large](docs/graphs/large.svg) · [verify](docs/graphs/verify.svg). Re-render with
`scripts/render-graphs.sh`.

## 🧱 Components

Each stage is a Fabro subgraph in `components/` that can be imported into your own workflows:

| Component | What it does |
|---|---|
| `bootstrap.fabro` | Materializes credentials, ensures the checkout (deepens Fabro's shallow clone, or clones from the image's baked-in repo), attaches warm caches, records base/head refs and the plan slug |
| `coverage.fabro` | opus checks the diff for uncovered behavior and adds tests |
| `simplify.fabro` | opus reviews the diff with the `ponytail-review` skill of the [ponytail](https://github.com/DietrichGebert/ponytail) plugin (bugs, risks, load, missing tests, speed, and code that can go), then a second opus session verifies each finding and implements the valid ones |
| `preflight.fabro` | Before the run's work starts, tries each wall's tool for real (CodeRabbit logged in, Codex and Gemini answering), and Claude, which the other stages run on, and records their state in `.fidfab/reviews/preflight.md`; stops at a gate when CodeRabbit is down, no independent reviewer answers or Claude does not (out of its usage limit, logged out) (re-check, or run with it down, recorded) |
| `codex-review.fabro` | Codex (astra) review with the prioritized review prompt, then opus verifies and addresses, writing `docs/plans/<slug>/review-codex.md`; when Codex fails, Gemini 4 Neon (on Vertex AI through LiteLLM, another vendor) reviews in its place and says so, and so does every later review of the run once Codex has failed, here or at the preflight (Fabro ends a run whose node fails three times with the same error, however many retries worked between); when both fail, a gate (retry once the limit is lifted, since Gemini's third failure in the run ends it, or continue without it, recorded in `.fidfab/reviews/`) |
| `claude-review.fabro` | Same review by Claude (opus), then a second opus session verifies and addresses |
| `coderabbit-review.fabro` | `coderabbit review --agent` in a script node that routes to a gate unless the review completed (routes, not fails: Fabro ends a run at a node's third failure, however many retries worked between); if CodeRabbit is not logged in it waits 3 minutes and checks again; a review that cannot run stops at a gate (retry, or Claude's built-in code review, recorded as such, which then does every later review of the run too); opus fixes issues following section "4. Fix Issues (Autonomous Workflow)" of the [CodeRabbit code-review skill](https://github.com/coderabbitai/skills) |
| `review-loop.fabro` | The three reviews above as one stage: Codex, Claude, CodeRabbit, then a script compares the branch diff with the one the pass began with; while a pass changed it, the three review the changed code again, five passes at most, and each pass's records are kept (`.fidfab/reviews-<n>/`). It imports the three components, so `scripts/sync-components.sh` puts it beside the workflow graph: `import="review-loop.fabro"` |
| `security-review.fabro` | opus security review of the changes, then verify and address |
| `personal-data-audit.fabro` | Codex decides whether the changes touch potentially personal data; if so runs the [Cloudflare security-audit skill](https://github.com/cloudflare/security-audit-skill) and opus addresses the findings |
| `commit-and-pr.fabro` | Descriptive commit, `gh pr create --fill`, the review records published as a [pull request artifact](docs/workflows.md#the-review-records), then title and body rewritten from the diff |
| `pr-summary.fabro` | The [change summary](docs/pr-summary.md) of the pull request: a script collects the facts of the diff, the checks and the run's records, opus explains them as JSON tied to those facts, a script checks that against its schema and the facts (twice refused, the facts alone are used), renders HTML and Markdown and publishes the artifact `change-summary` and a section of the description. Imported twice: once the pull request exists, and after the history rewrite. Never fails the run; `-I pr_summary=false` turns it off |
| `pr-steward.fabro` | Labels the pull request `steward-in-progress`, then an hourly loop: review threads (human-screened, replies approved before they are posted, and the commits the steward holds back before they are pushed; a stage that fails before its hold pushes them all the same, see [what the hold does not do](docs/workflows.md#review-comments-are-untrusted); unless `steward_gate=false`, or for threads that are wholly those of reviewers named in `steward_auto`), conflicts, CI; stops at a gate when the branch holds a workflow file GitHub refuses ([Workflow files GitHub refuses](docs/workflows.md#workflow-files-github-refuses)); exits when all clear |
| `logical-commits.fabro` | After the steward, if it ended green and quiet: opus rewrites the branch into logically related commits with meaningful messages, leaving the code unchanged, and force-pushes the pull request branch. Rewritten or not, the `steward-in-progress` label then comes off |
| `plan-with-files.fabro` | planning-with-files draft, human approve/revise loop |

## 🏭 How It Fits Together

```text
 you ──(fabro run / web UI / VS Code)──▶ local Fabro server ──▶ LiteLLM proxy (127.0.0.1:4000)
                                           │                       └─▶ Vertex AI: Gemini 3.8 Flash,
                                           │                           Gemini 4 Neon
                                           │  injects vault secrets and GITHUB_TOKEN
                                           ▼
                                   docker: fidfab:latest  (Ubuntu 26.04)
                                   ├── /workspace   clone of the target branch
                                   ├── claude-agent-acp ──▶ Claude Code (opus)           subscription
                                   ├── codex-acp ────────▶ Codex (astra)                 subscription
                                   ├── coderabbit --agent
                                   ├── pixi, rust, vite+, serena, cocoindex-code, gh
                                   └── fidfab-* helpers (bootstrap, diff, pr-status, …)
```

The Claude Code and Codex stages use your subscriptions; Fabro-native steps default to Gemini
3.8 Flash on Google Cloud Vertex AI, reached through a local LiteLLM proxy, and Gemini 4 Neon,
reached the same way, reviews in place of Codex when Codex is down. The Claude Code stages, the
former Fable ones included, run on the Opus the image's `claude` takes `opus` for, unless
`FIDFAB_MODEL_OPUS` pins an ID. An image built before 2026-12-22, or whose `claude` is older than
the adapter needs (the wrapper then warns and the adapter runs its own CLI), runs them on an
older Opus until `docker/build.sh` builds it again, and an account the API refuses that Opus
gets an older one (`tests/test-image.sh` prints the model;
[details](docs/setup.md#5-agent-credentials-fabro-vault)).

1. **Plan** -- you start a run with a goal (`--goal "…"` or `--goal-file task.md`). For
   `medium` and `large`, Claude Code (opus) first produces planning documents and pauses at a
   human gate; you approve or type feedback, as many rounds as needed.
2. **Implement** -- Claude Code implements the approved plan in the sandbox.
3. **Verify** -- the verification pipeline runs over the diff: a coverage check, a ponytail
   review (opus) that simplifies the change, then Codex (astra), Claude (opus) and
   CodeRabbit reviews, a security review and the personal-data audit. opus verifies and
   addresses the findings of each review and writes a Markdown record of the approach taken
   per finding. The Codex, Claude and CodeRabbit reviews are a loop: while the findings of
   a pass changed the code they review it again, five passes at most.
4. **Ship** -- opus writes the commit, opens the PR with `gh pr create --fill`, then rewrites
   the title and body from the actual diff and task context. The change summary for the
   reviewers is collected, explained, checked and published on the pull request.
5. **Steward** -- a loop (opus) addresses review threads, rebases on conflicts, fixes failing
   CI, then waits for the next pull request event, three hours at most (an hour where GitHub's
   event streams are not available), and repeats until the PR is quiet and green.
6. **Tidy** -- opus rewrites the branch's commits into logically related ones, without
   changing the code, and force-pushes the pull request branch. The change summary is then
   bound to the new head, or written anew where the steward changed the code.

The models, effort levels, and tools for each step are declared in the DOT graphs under
`.fabro/workflows/` and the components under `components/`; the prompts are plain Markdown
under `components/prompts/`. See [`docs/workflows.md`](docs/workflows.md) for the full
walk-through: what happens when a review cannot run, the effort level of each stage, the
steward gates and the history rewrite.

## 🚀 Quick Start

A run is `fabro run <workflow>` with a goal. Once the [setup](docs/setup.md) is done, from a
checkout that contains fidfab (this repository, a subtree, or a copy of
`.fabro/workflows/<name>/`):

```bash
# One-shot prompt -> implementation -> verified diff -> stewarded pull request
fabro run small  --environment fidfab --goal "Add a --threads flag to the converter; default to the CPU count"

# Plan first, approve it at a human gate, then implement
fabro run medium --environment fidfab --goal-file task.md -I plan_slug=2026-10-24-threads

# Research-backed roadmap of work items, each sized for `medium`
fabro run large  --environment fidfab --goal "Roadmap for streaming OME-Zarr writes" -I plans_dir=docs/roadmap

# Verification pipeline, pull request and steward for an existing branch
fabro run verify --environment fidfab --goal "Verify the current branch"

# Against another repository, from anywhere
fabro run fideus-labs/fidfab:small --environment fidfab --goal-file task.md --target OWNER/REPO@feature-branch
```

`--environment fidfab` is required: without it Fabro runs in its `default` image, where the
first stage fails with `fidfab-bootstrap: command not found`. Human gates are answered in the
terminal when `fabro run` is attached, or in the run page of the Fabro web UI. See
[`docs/workflows.md`](docs/workflows.md#running-workflows) for the inputs, the plan slug, the
gates, and how to use fidfab from another repository.

## 🛠️ Development

fidfab is small on purpose: a handful of Fabro components, the prompts they run, a Docker
image, and tests. All commands run from the repository root.

### 📋 Prerequisites

- Linux or macOS workstation with Docker (daemon running, your user can access the socket), or Windows WSL with Docker Desktop
- A GitHub account with push access to the target repository, logged in with the `gh` CLI
  (`gh auth login`; `fabro install` takes its GitHub token from `gh auth token`, which a GitHub
  App replaces with one scoped to each run's repository:
  [docs/github-token.md](docs/github-token.md))
- Subscriptions or keys: Claude Pro/Max (for Claude Code), ChatGPT Plus/Pro or an OpenAI API key
  (for Codex), a [CodeRabbit](https://www.coderabbit.ai) account with an agentic API key, a
  [Brave Search API](https://brave.com/search/api/) key
- A Google Cloud project with billing and the Vertex AI API enabled, plus a service account key
  for the local LiteLLM proxy ([docs/vertex-ai-litellm.md](docs/vertex-ai-litellm.md))
- Node.js 22+ on the host if you want `claude` and `codex` installed locally for login flows

### 🔧 Setup

```bash
git clone https://github.com/fideus-labs/fidfab.git
cd fidfab
scripts/litellm-proxy.sh init PROJECT_ID   # then put the service-account key where it says
scripts/litellm-proxy.sh start             # Gemini on Vertex AI through a local LiteLLM proxy
docker/build.sh                            # the sandbox image, for the host's NVIDIA GPU where it has one
scripts/setup.sh                           # every host step, interactive
tests/test-image.sh                        # tools, coderabbit, claude-acp, codex-acp
```

`scripts/setup.sh` installs Fabro, stores the agent credentials in its vault and registers the
`fidfab` environment; each step also runs on its own (`scripts/setup.sh litellm`). It does not
create or start the LiteLLM proxy, which needs your Google Cloud project and service-account
key. See [`docs/setup.md`](docs/setup.md) for every step by hand, and
[`docs/github-token.md`](docs/github-token.md) to give each run a GitHub token limited to its
own repository.

### 🏗️ Repository Structure

```text
components/              canonical Fabro subgraphs and prompts (edit here)
  prompts/               Markdown prompts; partials/ included with {% include %}
.fabro/
  project.toml           Fabro project metadata
  workflows/<name>/      workflow.toml + workflow.fabro + vendored components/ and review-loop.fabro (generated)
docker/
  Dockerfile             ubuntu:26.04 sandbox image
  build.sh               local build with optional baked-in target repository
  config/                Claude Code and Codex settings baked into the image
  rootfs/usr/local/bin/  fidfab-* helpers used by the workflows
  rootfs/usr/local/lib/fidfab/  jq library: quote.jq renders untrusted text inert, checks.jq counts a PR's failed and pending checks;
                         pr_summary.py and its schema, which fidfab-pr-summary runs
  litellm/config.yaml    LiteLLM proxy model list (Gemini on Vertex AI)
scripts/
  setup.sh               host setup (Fabro, git author, LiteLLM provider, Brave, agents, environment, doctor, GitHub App)
  litellm-proxy.sh       init/start/stop/status/test the local LiteLLM proxy for Vertex AI
  sync-components.sh     vendor components/ into workflow directories
  render-graphs.sh       docs/graphs/*.svg
  fabro-version.sh       the Fabro release CI validates with (.github/fabro-version): install it, move the pin, propose the move
tests/                   image tests, ACP smoke client, workflow validation
docs/
  setup.md               guided setup and each step by hand
  workflows.md           the pipeline in detail, running workflows, steward gates, commit history
  vertex-ai-litellm.md   Google Cloud project, service account, monitoring, and proxy setup
  github-token.md        GitHub App or scoped token for Fabro runs
  vscode.md              dev container, attaching to a running sandbox
  pr-summary.md          the change summary of a pull request: formats, evidence producers, freshness, failure
  examples/pr-summary/   a change summary of one of fidfab's pull requests, and a producer to copy
  testing.md             every test and what it checks
  limitations.md         known limitations
  graphs/                rendered workflow graphs
.devcontainer/           VS Code dev container on the sandbox image
```

### 📝 Commands

| Command | Description |
| ------- | ----------- |
| `scripts/setup.sh [step]` | Host setup: Fabro, git author, LiteLLM provider, Brave, agents, environment, doctor, GitHub App |
| `scripts/litellm-proxy.sh <command>` | `init`, `start`, `stop`, `status` or `test` the local LiteLLM proxy for Vertex AI |
| `docker/build.sh [--nvidia\|--cpu] [REPO BRANCH]` | Build the sandbox image for the host's NVIDIA GPU or for the CPU (by default, whichever the host has), optionally with a baked-in clone and warm caches |
| `tests/test-image.sh` | Run the image tests in `docker run`, passing credentials through |
| `tests/validate-workflows.sh` | `fabro validate` on every workflow, and the offline order, review loop, history, Fabro pin, `workflow.toml` drift and change summary checks |
| `docker/rootfs/usr/local/bin/fidfab-pr-summary --dir DIR dry-run` | Render the [change summary](docs/pr-summary.md#a-dry-run) of the checked-out branch into `DIR`, with no model and nothing published |
| `scripts/sync-components.sh` | Vendor `components/` into the workflow directories, the review loop beside each graph (`--check` compares the copies) |
| `scripts/render-graphs.sh` | Re-render `docs/graphs/*.svg` |
| `scripts/fabro-version.sh install\|bump\|propose` | The Fabro release CI validates the workflows with, pinned in `.github/fabro-version`: install it, move the pin to the newest release, open a pull request for the move ([docs/testing.md](docs/testing.md#the-fabro-release-ci-uses)) |

See [`docs/testing.md`](docs/testing.md) for every test and what it checks, and
[`AGENTS.md`](AGENTS.md) for the tests each kind of change needs.

## 📚 Documentation

- [Setup](docs/setup.md) -- the guided script and each step by hand
- [Workflows](docs/workflows.md) -- the pipeline in detail, effort levels, running workflows,
  review-comment gates, commit history, and using fidfab from another repository
- [Change summary](docs/pr-summary.md) -- the evidence-backed summary a run publishes on its
  pull request: formats, evidence producers, freshness, failure behavior, a dry run
- [GitHub token](docs/github-token.md) -- a GitHub App or a scoped token for Fabro runs
- [Vertex AI through LiteLLM](docs/vertex-ai-litellm.md) -- Google Cloud project, service
  account, monitoring, and proxy setup
- [VS Code](docs/vscode.md) -- the dev container, and attaching to a running sandbox
- [Tests](docs/testing.md) -- every test, where it runs, and what it checks
- [Known limitations](docs/limitations.md)

## 🤝 Contributing

Contributions are welcome. Start with [`CONTRIBUTING.md`](CONTRIBUTING.md) for the ground rules
and the development loop, and [`AGENTS.md`](AGENTS.md) for the repository layout, the
verification each change needs, and the Fabro constraints we have learned.

## 📄 License

[MIT](LICENSE) -- Copyright (c) 2026 Fideus Labs LLC
