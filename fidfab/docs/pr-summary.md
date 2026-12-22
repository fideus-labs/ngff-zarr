# The change summary of a pull request

A run writes a summary of its pull request for the people who review it: what changed and
why, how the flow of the code changes, which files to read with care, and what was checked,
on what evidence. It is published as a pull request artifact, with a short section in the
description. The component is `components/pr-summary.fabro`, the helper `fidfab-pr-summary`.

Each claim in it says its basis: observed in or read from the facts a script collected,
which it cites, or unverified, when no fact supports it; and it names the two commits it
compares. It is an aid to a reviewer. It is not the Fabro run's log, not the archive of the
run's reviews (that is the artifact `review-records`,
[workflows.md](workflows.md#the-review-records)) and no replacement for a review, a test or
the security review: it reports what those left as evidence, and says so where they left none.

[docs/examples/pr-summary/](examples/pr-summary/) has a summary of one of fidfab's own pull
requests, and the command that renders it again.

## What a reviewer gets

- **The artifact `change-summary`**, in the pull request's **Artifacts** tab: one HTML page
  with a short overview, the two commits (their size links to GitHub's comparison of the two,
  `<base>..<head>`: the diff the facts count, not the one from their merge base, which differs
  where a base named by hand has commits of its own), the changes, a diagram of how the flow changes, a
  tour of three to six places in the code, a verification table and the evidence each row
  rests on, measurements where the repository produced any, limitations and provenance. The
  page is one file: no script, no style sheet or image fetched from elsewhere, light and dark
  by the reader's setting.
- **A section in the description**, between the markers `<!-- fidfab:pr-summary:start -->` and
  `<!-- fidfab:pr-summary:end -->`, each a line of its own: the overview, the commits, the
  files to read first, the diagram as Mermaid (which GitHub draws in a description), the
  count of verification rows by status with every failure by name, and the link to the
  artifact. At most 6000 characters: the diagram, then the files are left out before it
  grows beyond that, then the failed rows are named as far as they fit and the rest counted
  (`- and 3 more failed rows, named in the full report`), and last the overview is left to
  the report. The markers, the two commits, the tally and the link always stay.
- **The same report in Markdown**, kept beside the HTML, and published in its place where
  GitHub does not take the HTML.

A trivial change gets no diagram and no tour: documentation alone, a deletion, binary files.
Added, changed and removed parts are told apart by a mark (`+`, `~`, `-`), a word and the
stroke of a line, never by colour alone, and the diagram has its description in words.

A status in the verification table is `passed`, `failed`, `skipped`, `unavailable`, `unknown`
or `stale`, and is what the evidence of its row says, never more:

| Evidence | Status |
|---|---|
| A GitHub check of the pull request's head | `passed` (success), `failed`, `skipped` (skipped or neutral), `unknown` (still running, with no run of the head ended, or a result GitHub gave no verdict on); `stale` where that head has other code than the commit compared |
| A review record of the run (`.fidfab/reviews/*-response.md` and the like) | always `unknown`: a record shows that a review ran and how its findings were handled, which is no verdict. No row says the code is secure or that tests pass because a review said so |
| An evidence producer of the repository | `passed` (it ran and its output was accepted), `failed`, `unavailable` (a tool or an input is missing, or the comparison it was asked for has no base), `skipped` (the run did not approve repository commands) |
| None | `unknown` or `unavailable` only |

A row with several pieces of evidence has the worst of them, and every failed fact is in a row.
Where the facts hold a check, a producer's result or a review record, a row cites one of them:
an empty table, which says that no evidence was collected, is left for when none was.

## How a run makes it

`small`, `medium`, `verify` and `large` import the component twice: once the pull request
exists (after `commit-and-pr`), and again after the history rewrite. Five jobs, and a model
in one of them:

1. **collect** (`fidfab-pr-summary collect`, no agent) writes `facts.json`: the two commits,
   every file, hunk and symbol that differs, the commits between, the run's review records,
   GitHub's checks, and what the repository's evidence producers measured.
2. **explain** (Claude opus) reads the facts and the diff and writes `summary.json`: prose, a
   diagram as nodes and edges, a code tour, a verification table. It writes no HTML, no
   Markdown and no link, and each entry cites the ids of facts. It does not read the pull
   request's comments, and runs with `fidelity="truncate"`, so no earlier stage's output
   reaches it. It may write in `.fidfab/summary/`, though its prompt asks for `summary.json`
   alone: `state.json` keeps the SHA-256 of `facts.json` as the helper wrote it, and check,
   render and publish refuse facts with another, so that a model that "corrected" a fact (a
   failure) in place of its row has no summary pass against it. A guard against that
   mistake, not against an agent set on it: it could write the state too, and holds the
   run's token anyway.
3. **check** (`fidfab-pr-summary check`, no agent) holds `summary.json` to its schema and to
   the facts. A summary that does not hold goes back to the agent once, with the findings; a
   second one that does not hold is replaced by a summary from the facts alone, which is also
   what a failed or usage-limited agent leaves.
4. **render** and 5. **publish** (`fidfab-pr-summary publish`, no agent): the same HTML,
   Markdown and description section for the same input, then the artifact and the description.

`plan` decides which of them run, and says why in its output: `generate` (no summary of this
code and base yet, or only one from the facts alone, which the second import has the agent
write again), `rebind` (the summary describes this code, only the commits moved: publish
alone, no agent) or `off`.

Nothing here fails a run or changes what another stage found. Every stage has an
`outcome=failed` edge that leads on; see [When something fails](#when-something-fails).

## Configuration

| Setting | Default | What it does |
|---|---|---|
| `-I pr_summary=false` | `true` | No summary: no stage of the component runs but `plan`, and `settle` publishes nothing. The steward's wait gives it the input; the `run_complete` hook is given none, so `plan` records it in `state.json` for that hook |
| `-I summary_evidence=true` | `false` | Run the commands the repository declares in `.fidfab-evidence.toml` ([Evidence producers](#evidence-producers)) |
| `.fidfab-evidence.toml` in the repository | none | What the repository can measure or draw for a summary. Without the file, and without the input, the summary is made from git and GitHub alone |

There is nothing to install: the helper is Python's standard library (3.11 for
`.fidfab-evidence.toml`), `git`, `jq` and `gh`, all in the image. It draws the diagram itself,
so the image has no Mermaid CLI, no browser and no font for it.

## Commands

`fidfab-pr-summary [--dir <dir>] <command>`, in a checkout:

| Command | What it does |
|---|---|
| `collect [--base <commit>] [--head <commit>] [--offline] [--evidence]` | Writes `facts.json`. `--offline`: no fetch and no request to GitHub. `--evidence`: run the producers |
| `check [--route \| --fallback]` | `summary.json` against the schema and the facts; exit 1 and the findings on stderr. `--route` prints a label for the graph (`valid`, `invalid`, `fallback`) and writes the findings to `validation.md`; `--fallback` writes the summary from the facts alone |
| `render` | Writes `report.html`, `report.md` and `description.md` |
| `publish [--dry-run]` | Renders, publishes the artifact and brings the description's section up to date. `--dry-run` sends nothing and says what it would send |
| `settle` | `publish` for a moment without a stage: see [Freshness](#freshness) |
| `plan` | For the graph: `generate`, `rebind` or `off` |
| `dry-run [--base <commit>] [--head <commit>] [--summary <file>] [--checks] [--evidence]` | `collect`, `check` and `render` with no request to GitHub (`--checks` reads the pull request's checks, and only reads) |
| `schema` | Prints the JSON Schema of `summary.json` |

### A dry run

On a host, from a clone of fidfab, for any checkout with the branch checked out:

```sh
cd /path/to/repository
/path/to/fidfab/docker/rootfs/usr/local/bin/fidfab-pr-summary --dir /tmp/summary dry-run
```

This compares `HEAD` with its merge base with `origin/main`, or the local `main` where there
is none (or with `--base <commit>`), and writes
the reports to `/tmp/summary/` from the facts alone: nothing is published, no model is asked,
and the repository's producers do not run unless `--evidence` says so. With
`--summary <file>` it checks and renders an explanation you wrote or kept, the one already in
that directory included. In a sandbox the helper is on the `PATH`.

`--dir` names a new or an empty directory, or one the helper wrote (it holds the helper's
`state.json`): the commands replace and remove files there by name, so any other directory,
a checkout say, is refused before a file of it is touched. A dry run into the run's own
`.fidfab/summary/` replaces the run's summary, and is marked as a dry run's: `settle` never
publishes it, and the next `plan` has the run write its own.

## Where the output is

`.fidfab/summary/` at the top of the checkout, wherever a command is started (`--dir`, or
`FIDFAB_SUMMARY_DIR`, read from where it is started, names another), which is the run's
state and never committed (`fidfab-state` carries `.fidfab/` to a fork in git notes):

| File | What it is |
|---|---|
| `facts.json` | The collected facts (`fidfab.pr-facts/1`) |
| `summary.json` | The explanation (`fidfab.pr-summary/1`) |
| `validation.md` | What the last check found, while the summary does not hold |
| `report.html`, `report.md`, `description.md` | The reports; `report-compact.html` where a smaller page was made for GitHub |
| `evidence/<producer>/` | The images the reports show, by the names collect gives them (`base-1.png`, `head-1.png`, …), and nothing else of the producers'. The next collection removes these names and no other file |
| `state.json` | The tree and the base the summary describes, the SHA-256 of `facts.json` as the helper wrote it, the artifact and the commits it is published for, and the last reading of GitHub's checks for those facts ([Freshness](#freshness)) |
| `publish.md` | What the last publication did, and what it could not do |

## The facts

`collect` reads commits, never the work tree, and records:

- **The comparison.** The head is `HEAD` (or `--head`). The base is the merge base of the head
  with the pull request's base branch as `origin` has it after a fetch: what the pull
  request's "Files changed" shows. `--base <commit>` names another base, and the report then
  says "a base named for this report, not the merge base". Both commits are recorded in full,
  with their trees, and the repository from `origin`'s URL, a credential in it left out.
- **Files, hunks and symbols**, from `git diff -M`: each file's status, lines added and
  deleted, whether it is binary, its kind (code, test, docs, config, binary), its hunks and
  the names its added lines define. A file whose content is another changed file's (a vendored
  copy) says so, and is left out of the explanation.
- **Commits** between the two, without the empty ones (a checkpoint of a stage that changed
  nothing).
- **Review records** of the run, by name and size, only for the code in the checkout. Their
  text is not read. Nothing else under `.fidfab/reviews/` is listed: the steward keeps text
  from the pull request there.
- **Checks**, from `gh pr view --json statusCheckRollup`, each run counted as the steward
  counts it (`checks.jq`), a check failed where one of its runs failed. The rollup keeps every
  run of a check, and a commit pushed again (the trim takes the branch back to a commit that
  was the head before) has the runs of each time it was the head. A run that was cancelled is
  named and not counted where a later run of the check stands beside it, or where it ended
  while another commit was the head (when the checks were last read for another head): a push
  to that one cancelled it, as a concurrency group does. Otherwise a cancelled run is a
  failure, as for the steward. A failure beside a later pass still counts: the rollup does not
  say whether two runs are one check run again or the runs of two events, which test other
  code (a push's commit, a pull request's merge). A run still going says nothing yet: where a
  run of the check for this head has ended, that decides (a pass beside a run queued since is
  `passed`, its detail says `in progress`), and the steward, which waits for every run, counts
  it apart. A collection of a head with the tree, the base and the pull request of the facts
  it replaces (the summary written anew at a checkpoint) starts from the last reading of their
  checks, as a summary bound again does ([Freshness](#freshness)): a check read for an earlier
  head with this tree, which GitHub does not list for this one yet, stands as it was read,
  a failure included, and a run cancelled before that reading is not counted. Of the head
  itself, GitHub's listing alone counts: the rollup keeps every run it has.
- **Evidence** of the repository's producers.
- **Limitations**: whatever of the above could not be read, or was cut short.

Each fact has a stable id, which is all a summary can cite:

| Id | Fact |
|---|---|
| `file:<path>` | A file that differs |
| `hunk:<path>#<n>` | Its n-th hunk |
| `commit:<first 12 of the sha>` | A commit of the branch |
| `record:<folder>/<name>` | A review record, as `record:reviews/security-review-response.md` |
| `check:<workflow>/<name>` | A GitHub check |
| `evidence:<producer id>` | What a producer measured |

Bounds, so that a large change costs no more than a small one: 200 files listed (those with
the most lines changed; the others counted), 40 hunks and 20 symbols a file, 50 commits, 60
checks (the failed first, then those the summary cites, then the running, then the others
in GitHub's order, each by what GitHub says of the head; those GitHub lists and are left out
are counted by status, and both reports and the description say how many), 40 records,
400000 lines of diff read. A change of more than 60 files or 3000 lines is
`large`: the agent is told to read its main thread, not all of it, and to say what it left
out. `summary.json` holds 64 KiB at most, a tour step shows 30 lines, the HTML page 900 KiB
(figures, then code excerpts, are left out of a page beyond that).

## The explanation and what it is held to

`fidfab-pr-summary schema` prints the schema of `summary.json`, whose descriptions say what
each field is for: `title`, `overview`, `purpose`, `changes`, `attention`, `diagram`, `tour`,
`verification`, `limitations`. `purpose` and each change say how they are known (`basis`):

- `observed`: the cited facts show it (a file was added, a function removed);
- `interpretation`: the author's reading of the cited facts (what the change is for);
- `unverified`: nothing among the facts supports it.

The report prints the basis with the claim. `check` refuses a summary, with a sentence for
each finding, when

- it does not match the schema, holds a control or text-direction character, or is too large;
- it cites an id the facts do not have, or an `observed` or `interpretation` claim, or a
  changed part of the diagram, cites none;
- a path is not a file in the commit it is named for, or a tour step's lines are not in that
  file (the head's, or the base's for removed code), or it points at more than 120 lines;
- the tour has one or two steps (three to six, or none);
- the diagram does not hang together: two nodes of one id, an edge to no node or from a node
  to itself, the same edge twice, a node without an edge, or nothing but unchanged context;
- a verification row's status is not what its evidence says, a row without evidence claims
  more than `unknown` or `unavailable`, or a failed fact is in no row;
- the facts hold a check, a producer's result or a review record, and no row cites one.

What it cannot check is whether the prose is true to the code. The ids prove that the facts a
claim names exist, not that they support the claim; a diagram's edge is held to be between
two nodes that exist, not to be a call the code makes; a tour step's text is held to point at
lines that exist, not to describe them rightly. That is why a claim shows its basis and its
evidence, and why the provenance of every report says who wrote the explanation.

## Publication

The report is published with one request,
`PUT /repos/{owner}/{repo}/pulls/<n>/artifacts/change-summary` (`gh api`), with the type
`embedded_html` and a `commit_oid`: GitHub's pull request artifacts, a public preview since
2026-12-15. They are not the artifacts of GitHub Actions: those belong to a workflow run and
are downloaded, these belong to a pull request and are read in its Artifacts tab.

- **The name is stable.** A `PUT` by name saves a new version of the run's own artifact, so
  a refresh replaces the report and adds none.
- **It is tied to the commit it evaluated**, in full. GitHub lists, of an artifact, the
  version of the pull request's head. So the helper publishes a version only for a commit
  that has the tree the facts describe: the pull request's head, once it has that tree and
  the same base, and the commit below it that last changed a file, which is the head again
  when the checkpoints above it are trimmed at the run's end. A report of other code than
  the pull request's is not listed as current, since it is tied to no commit the pull request
  then has. The page names that commit, never one above it.
- **The head first.** Its version is the one GitHub lists, so the head is sent the report
  first, and the document is tried against it (below); the commit that last changed a file
  is sent the same file after it. A commit is sent only a version it lacks: `state.json`
  keeps the SHA-256 of what each of the two has, so a checkpoint, which moves the head and
  leaves the report as it was, costs one request. Where the request for that commit fails,
  the head's version stands and `publish.md` says so; the next publication sends that
  commit alone.
- **Before anything is sent** the pull request is read again: a head with another tree or
  another base gets no publication ([Freshness](#freshness)). The base is the one GitHub
  names now: its branch (a retargeted pull request names another), and the merge base with
  its tip (`baseRefOid`, fetched where the checkout lacks it). A base that cannot be fetched
  is not known to be the same, and counts as another. The description is written only after
  the same check of the pull request as it is then. Where the section is to be marked out
  of date, the description is read again after the section was rendered, and the notice goes
  into it as it is then: what someone wrote meanwhile stays. Where that read fails, nothing
  is written; where the pull request moved again in between, the notice is weighed anew
  against the head and the base it has now.
- **The description** is read again after the requests, and only the text between the two
  markers is replaced, or the section added at the end where there is none: every other
  character stays. A marker counts only as a line of its own (with or without a `\r` before
  its line end); quoted in a sentence, a code span or a fenced code block (an example of the
  author's) it is the author's text. Nothing is written where it is already up to date, where
  the markers were changed into something that is not one pair in order, where the
  description ends inside a fenced code block (a section added there would be code, and no
  later edit would find it), or where the section would take the description past GitHub's
  65536 characters; nor by `settle` where only the tally of the checks' statuses would
  change ([Freshness](#freshness)). Fences are read at the top level: one indented inside a
  list item is not seen.
- **A request that fails** on GitHub's side (`5xx`), gets no answer, or is rate-limited (`429`,
  or a `403` with `Retry-After`, `x-ratelimit-remaining: 0` or a message that says so) is sent
  again, three times in all, after the delay GitHub names. A delay of more than two minutes
  is not waited for, and the stage spends seven minutes on its requests at most.
- **Where GitHub refuses the document** (`409`, `413`, `422`), a smaller page goes instead
  (no figures, no code excerpts), then the Markdown report as the artifact
  `change-summary-markdown` of type `generic`: an artifact keeps the type it was made with,
  so the Markdown has a name of its own. The description says which one it links, and why.
- **Where GitHub does not take the head's version but has one of the same code**, for the
  head or for the commit below it (a checkpoint's request that got no answer, a report whose
  checks got further), the artifact and its link stay: the page by its number shows what
  GitHub has. Where that is this very report, the head lacks a version of it, which
  `publish.md` says, and the description stays as it is. Where it is an earlier rendering
  (its checks, or the summary's words, of before), the description says that it links an
  earlier rendering of the same code and where this one is kept; `settle` leaves the
  description as it is where only the checks got further, as it would have anyway (the state
  keeps, for each version GitHub has, a digest of what it was rendered from but for the
  checks: where the summary's words differ, even where the section does not show them, the
  notice is written). The next publication sends it again.
- **Where GitHub takes none** (a repository or a token without the preview, another host, no
  `gh`), and has no version of this code from before, the description's section still
  carries the overview, the diagram and the verification counts in Markdown, and says that
  the full report is not on the pull request and where it is kept.

It is published with the run's token and the Pull requests permission (write), which the
run has for opening the pull request ([github-token.md](github-token.md)); nothing is added
to what a run may do, no gate is passed, and no other account's artifact can be replaced.

## Freshness

A summary describes two commits and nothing later, and says so. Between two publications the
pull request moves, and the summary follows by these rules:

| What happened | What the summary does |
|---|---|
| Fabro's checkpoint commits moved the head, the files are the same | Bound again: the same report, published for the new head. As the steward's wait begins and as it ends, and after the run's last push (`fidfab-pr-summary settle`). The description's section is written again only where it then says something else of the code or the report (the head commit it names, the artifact, a failure, the out-of-date notice), not for how far the checks got: see below |
| GitHub's checks finished, or changed | Read again whenever it is bound again: each row's status is computed anew from its evidence (where the evidence of a row says something else than when the row was written, its name and note are ours, from the facts: the author's words were of the earlier reading, "the build passed" over a failure), and a check that was not there, or that failed since and no row cites, gets a row (where the table is full, a failure takes the place of the last row that shows none; where the new ones are too many for a row each, they come in groups whose names say no status). A summary from the facts alone is written from them again, so its rows group the checks as they are now. Where a row that cites several checks fails, the description names the checks that failed. A check GitHub does not list for the new head, as for any head pushed seconds before, stands as it was read for the earlier head with this tree, and says for which; so does a check that passed, failed or was skipped there and has no run of the new head that ended (one queued since the push, or only runs a push cancelled while another commit was the head, as after the trim, whose settle is the run's last word), which its detail adds. A failure of the new head is its own. The checks stand as last read, not as the facts were collected: each reading is kept in `state.json` for the facts it was made against, whether or not it changed what they say, with the head it was read for and when. So failures that only the summary from the facts alone could show stand at the next checkpoint too, where GitHub lists no check yet, and a checkpoint read with the same results as the commit below it is a head that was seen all the same: after the trim, a run of that commit cancelled before the checkpoint was last read is not counted. That is weighed against every check GitHub lists, before the bound of 60, which keeps the failed first, then the checks the summary cites, then the running, each ranked by what GitHub says of the new head; those left out are counted only of the checks GitHub lists, so that the next reading of the same checks finds the same facts and sends nothing. No agent. Where the summary cannot show what GitHub says now (a failure for which no row is left, every row failing as well; a check whose status changed and that the summary cites outside the table, in a change, the purpose, a tour step or a node, where its author's words were of the earlier reading), the summary from the facts as they are now is published in its place, never the statuses of before, and keeps the time the checks were first read so until they change again, so that a settle after it sends nothing; `summary.json` stays as it was written, and the next `plan` has it written anew. Where even that does not hold, nothing is published as current, and the section is marked out of date |
| The steward changed the code | The section in the description is marked **Out of date** at the steward's next wait, and nothing is published as current. When the steward is done and the history is rewritten, the second import collects, explains and publishes anew |
| The base branch moved, the branch was not rebased | Nothing: the merge base, and so the comparison, is the same |
| The branch was rebased, or the pull request was retargeted to another base branch | Another comparison: marked out of date, then written anew. So is a base whose tip GitHub names and the checkout cannot fetch, and a retarget to a branch whose tip is the old base's commit: the merge base is the same, the base branch is not |
| The history rewrite replaced the commits and kept the tree | Bound again, after the tree was compared: the report names the new head, its links point at it, and a claim that cited a commit that no longer exists cites it no more. If such a claim then rests on nothing, the summary is written anew instead, and until then the one from the facts alone is published |
| A rewrite that changed a file | It is a change of the code: written anew |
| The head moved while the report was being published | The description is read again after the requests; a head with other code gets the out-of-date notice |
| The head moved on to other code again before a new summary was published | The section, which names the code of the summary published before, is marked out of date as it stands: the facts, collected since for the code in between, no longer describe it |

"Bound again" never changes the report's words about the code. Whether the code is the same
is decided by the git tree of the commits, not by their ids.

`settle` runs where no stage can: in the steward's `wait` node, as it starts to listen (in the
background, so that the listener, which hears no event from before it attached, is not held
up) and again when the wait ends, before the status check, when the checks of the head it
bound have run (two minutes at most each, silently), and in a `run_complete` hook of each
`workflow.toml`, after the hook that trims the checkpoints. It starts no agent, never fails,
and does nothing where there is no summary, where the summary is a dry run's, or in a run
started with `-I pr_summary=false`.

The report `settle` publishes has the checks as it read them. The description's section it
leaves as it is where the section would differ only in the tally of the statuses (and in the
checks past the bound of 60): an edit of the description between the wait and the status
check can start a check of its own (a workflow on `pull_request: edited`, a title linter
say), which the status check would find running, so the steward would wait again, and the
next edit start the next check. A failure, another head commit, another artifact or the
out-of-date notice is written. So the tally in the description is the one of the last time
its section was written, and says when GitHub's checks were read for it; the pull request's
own checks, and the report, are more recent.

## Evidence producers

A repository can add real measurements and figures to its summaries: screenshots, image
comparisons, metrics, benchmarks. It declares commands in `.fidfab-evidence.toml` at its root;
[docs/examples/pr-summary/producer/](examples/pr-summary/producer/) is a working one.

```toml
version = 1

[[producer]]
id = "prompt-size"                 # lower-case letters, digits, hyphens; the fact is evidence:prompt-size
title = "Size of the prompts"     # 1 to 100 characters, no control or text-direction character
kind = "metric"                    # screenshot, image-comparison, metric or benchmark
command = ["sh", "evidence/words.sh"]   # an argument list; no shell reads it
compare = true                     # run at the base and at the head commit
timeout_seconds = 30               # default 120, at most 900
lfs = false                        # true: the data of Git LFS files, not their pointers (fetched)
requires = ["sh", "find", "wc", "jq"]  # programs that must be installed, else: unavailable
inputs = ["evidence/words.sh"]     # files both runs read: a comparison needs them the same (1024 bytes a path at most)

[producer.parameters]              # recorded, and passed as FIDFAB_EVIDENCE_PARAM_<NAME>
dir = "components/prompts"         # a string, number or boolean of 200 characters at most, no NUL
```

The command is started in a checkout of the commit it measures, one of its own for each run (what a
producer changes there no later one sees), every file of it and without
`.git` (through an index of its own: `git archive` would leave out what `.gitattributes` marks
`export-ignore`, a repository's benchmarks or tests often; a Git LFS file as its pointer unless the producer sets `lfs = true`), with `FIDFAB_EVIDENCE_OUT` (an empty directory), `FIDFAB_EVIDENCE_SIDE` (`base` or
`head`) and `FIDFAB_EVIDENCE_REVISION` (the commit). It writes
`$FIDFAB_EVIDENCE_OUT/evidence.json`, with at least one image for a `screenshot` or an
`image-comparison` and at least one metric for a `metric` or a `benchmark`; an output without
one is refused, and the run is `failed`, as is one whose strings are not Unicode text (a lone
surrogate, which JSON's `\ud800` gives). `conditions` and `dataset` say what was measured and
how, in the same words at both commits: the helper records which commit each run measured.
Each image a comparison sets beside the base's has the base's title at its place in `images`,
and each metric the base's name and unit.

```json
{"metrics": [{"name": "Markdown words", "value": 5120, "unit": "words"},
             {"name": "time", "value": 9.1, "unit": "ms", "samples": [8.7, 9.1, 9.6], "lower_is_better": true}],
 "images": [{"path": "home.png", "title": "Home page", "alt": "The home page with the new menu"}],
 "conditions": "3 runs after 1 warm-up, release build",
 "dataset": "data/input.txt"}
```

What the report then shows, and what it will not:

- **The record of each measurement**: the command, its time limit, the parameters, both
  commits and whether each was measured, the inputs and whether they are the same in both,
  the conditions and the data set as the producer states them, the platform, the CPU count
  and the image target.
- **A comparison only where both commits were measured, alike.** With `compare = true` the
  command runs at the base and at the head with the same parameters. Where the base cannot be
  measured (the command or an input is not in the base commit, the run failed), the result is
  `unavailable`, the head's numbers are shown as the head's alone, and no difference is
  printed. Where both were measured but not alike (a declared input, or the command where it
  is a file of the repository, differs between the commits, or the producer states another
  data set or other conditions for each), the result is `unavailable` too: both numbers are
  shown as measured, with the reason, and no difference and no figure of the base beside the
  head's. So is a comparison with nothing to set side by side of what the producer's kind
  gives: no metric of one name and unit at both commits (a unit that changed, `s` at the base
  and `ms` at the head, a metric renamed), or, for a screenshot or an image comparison, no
  figure of the head with the title of the base's figure at its place. A metric the base
  measured and the head did not is shown with the base's number, as measured, beside "not
  measured". Without `compare`, the base column says that no base was asked for.
- **Numbers with their spread, and no verdict.** A metric with `samples` shows how many, the
  smallest, the largest and the standard deviation, and the report says where the ranges of
  the two commits overlap. No test of significance is made, and every table ends by saying
  so: the report never calls a difference an improvement or a regression, and the agent is
  told not to either.
- **Images as files, not as generated pictures.** PNG, JPEG, GIF or WebP, read through to
  their last byte: a PNG's chunks with their checksums, from its header to its end, and its
  pixel data inflated to the size the header gives; a JPEG's segments to its frame, and its
  end marker as its last bytes; a GIF's blocks to its trailer; a WebP's chunks to the size its
  header gives, each image chunk (an animation's frames too) with its bitstream's header. A file that only starts as an image does (its signature alone, one cut short)
  is refused, and the run is `failed`. Only PNG's pixel data is inflated; the coded data of
  the others is walked, not decoded. What a capture or conversion tool writes beside the
  pixels is dropped as the image is read, before it is hashed, kept or embedded, and the image
  must still be whole without it: a PNG keeps only the chunks that draw it (`IHDR`, `PLTE`,
  `tRNS`, `gAMA`, `cHRM`, `sRGB`, `sBIT`, `pHYs`, `bKGD`, `IDAT`, `IEND` and APNG's `acTL`,
  `fcTL`, `fdAT`), so loses its text, `eXIf`, `tIME` and `iCCP` chunks; a JPEG loses its
  `APP1` to `APP13`, `APP15` and comment segments (EXIF, XMP, ICC, IPTC); a GIF its comments
  and every application extension but an animation's loop; a WebP keeps only `VP8X`, `VP8 `,
  `VP8L`, `ALPH`, `ANIM` and `ANMF`, so loses its `EXIF`, `XMP `, `ICCP` and unknown chunks,
  and the flags of the three. Such metadata may name a person, a device or a place, and the
  producer's author never chose it. The pixels are not screened: a name or an identifier drawn
  in the image is published as drawn. 256 KiB each and 1 MiB together at most, at most eight a
  producer, embedded in the page. Collect writes an image to `evidence/` only once it has the
  output of every producer, and only one the report shows: an image of an output that was
  refused, one of the base without its pair, or one past the 1 MiB is not written, so it is
  not saved with the run either. The page embeds an image only as it was collected: read
  beneath `evidence/` without following a link, and with the size, type and SHA-256 recorded
  then. A file put in its place since is left out, and the report says so. Nothing in a report
  is drawn by a model.

### What a producer may do

Its commands are the repository's own code, run by the run: the same trust as a test the
implementation stage runs, and no more than that is assumed.

- **Approval.** Nothing runs unless the run was started with `-I summary_evidence=true` (or
  `--evidence` on a command line). Without it the producers are listed as `skipped`, and the
  report says they were not run. The declaration is read from the head commit, so a pull
  request can change it: approve it for branches whose authors you would let run tests.
- **No token handed over.** The command's environment has no variable whose name reads like
  a credential (`*TOKEN*`, `*SECRET*`, `GH_*`, `GITHUB_*`, `FABRO_*`, `ANTHROPIC_*`, and the
  like), and a home directory of its own. That keeps a token out of what a producer runs by
  accident, not from a producer that looks for one: it is a process of the sandbox's user
  (root), on the sandbox's file system and network, and can read what that user can, the
  environment of the stage that started it (`/proc/<pid>/environ` of its parents) and the
  file of Fabro's git credential store that the `gh` wrapper reads included. It does not run
  as another user: the toolchains a producer needs (pixi, cargo, uv and their caches) are
  root's, under a home no other user may enter. So the approval above is the boundary, not
  the environment. The requests that publish are made later, by the helper, never by a
  producer.
- **Limits.** Its time limit, 30 minutes for all producers of a collection and their
  checkouts (a checkout still going when they end is stopped, with what git started for
  it, a smudge filter's processes included, and its producer is `unavailable`), 16 MiB for any
  file it writes, eight producers, 40 metrics, each a number of at most 1e300 in size (a
  difference of two still fits a float). Whatever it leaves running is ended. An output the
  helper cannot read for a reason it did not foresee is refused as one that breaks the
  interface: the run is `failed`, and the summary is made all the same.
- **Safe paths.** An image is read only as a plain file inside the producer's own output
  directory: no absolute path, no `..`, no symbolic link on the way, no URL. The directory,
  `evidence.json` and the images are read a name at a time through a descriptor of the
  directory taken before the command ran, following no link: a producer that puts a link in
  place of the directory it was given has written no `evidence.json`. A declared input,
  and the command where it is a file of the repository, is not a symbolic link and lies under
  none: git compares a link by the path it holds, the command reads what it points at, so
  two different files would pass for the same. Such a producer is `unavailable`, with the
  reason. Collect writes the images it keeps beneath `evidence/` without following a link
  either, and as new files: a folder put there as a link is not written through, and its
  figures are left out of the report.
- **No logs.** What a command prints is not published and not kept with the run; the output
  of a failed one stays in a temporary directory of the sandbox, which the stage names.
- **Nothing fetched.** fidfab installs no tool and downloads no data set for a producer. A
  missing program (`requires`) or input is `unavailable`, with the reason, and the summary is
  made without it. A file of Git LFS is its pointer in the checkout: the smudge filter, which
  the image configures for every repository, would fetch each LFS file of the commit that the
  local store lacks (the base's, often), with the stage's credentials, and fail the checkout
  of every producer where one cannot be fetched. A producer that needs the data declares
  `lfs = true`: its checkouts run the filter (every LFS file of the commit, not only those it
  reads), a fetch that fails makes it `unavailable`, and the report says that its checkout had
  the data.

## Untrusted text

The repository's text, the model's explanation and a producer's output are data. None of it
is run, and none of it reaches a report unescaped:

- The model writes plain text in fixed fields. The renderer makes every link, and only to
  the repository's own commits and files and the pull request's artifact, from the facts.
- In HTML everything is escaped and no attribute or URL is taken from the text; in Markdown
  the characters that start a link, a tag, a code fence or emphasis are escaped, and code is
  fenced with a fence longer than any in it; in Mermaid a label is a quoted string of
  entities, and each line of the diagram is held to the few forms the renderer writes. Nor is
  a label Markdown: Mermaid 11 before 11.12 lexes every flowchart label with `marked` and
  draws `Unsupported markdown: list` in place of one that is a list item (the marks `+ ` and
  `- `, a model's `2.`), and so for a link or struck text (11.4.1, 11.6.0 and 11.9.0, read in
  the published packages on 2026-12-20). So a `+`, `-` or digit that starts a label, every `_`
  and `~`, and the `:` of `://` and the `.` of `www.` are entities as well (`#43;`), which the
  lexer does not read and every version draws as the character. GitHub's viewer had Mermaid
  12.3.0 when this was written, which draws such labels as they are; the entities hold for an
  older one too (GitHub Enterprise Server, another viewer of `report.md`). A name
  that a code span cannot hold (it has a backtick, a pipe that would end a table's cell, or a
  line feed or carriage return, which git takes in a file's name and Markdown takes for the
  end of a line) is an HTML `<code>` on one line, inside which Markdown still reads links and
  images: its text is escaped as a paragraph's is. A tour step or a file to read first may not
  name such a path; a claim may cite it.
- Control and text-direction characters are refused in a summary and removed elsewhere. The
  summary from the facts alone copies a producer's title and the path a copy has the content
  of, so a declaration whose title holds one is refused (its row is named by the id), and a
  copy of a file whose name holds one says "another changed file". A lone
  surrogate (JSON's `\ud800` to `\udfff`), which UTF-8 cannot hold and so no report, is refused
  in a summary and in a producer's output.
- Strings that read like a credential (GitHub, Anthropic, OpenAI, AWS and Slack tokens, a
  JWT, a private key, a bearer token, the password of a URL, and a value of 16 characters or
  more, with a letter and a digit, assigned to a name like `TOKEN` or `PASSWORD`, wherever it
  stands in its line) are replaced by `[redacted]`, and the report says how many were taken
  out. A value that ends in 16 letters is taken for an identifier and kept. The filter reads a
  line, or a paragraph, to its first 4000 characters: two of its patterns take time with the
  square of a line's length (a line of 1 MB, a commit's subject or a line of code, would take
  minutes), and a report shows 200 characters of a line of code or a subject, so a credential
  that starts in what is shown starts before the cut and is taken out up to it. A URL's
  password is one only before its `@`: where the cut falls inside it and the line runs on to
  that `@`, the password is taken out up to the cut as well. Ids are shown
  through the same filter, since a check's id holds the name GitHub gives it. What GitHub,
  `gh` and a producer say (a check's name, an error, a producer's conditions, data set,
  metric names and image titles) is cleaned so already when it is collected, before
  `facts.json` is written: `.fidfab/summary/` is saved to `origin` with the run's state. A
  check's name, its id, is its workflow's and its own, each cleaned whole and then cut short
  (60 and 80 characters); where the cleaning or the cut took something out, or the name alone
  could be another check's (a `/` or ` #` in either part, a check without a name), a digest of
  the whole name GitHub gave follows it (`#` and ten hex digits). Whether it does depends on
  the check alone, so that a check keeps its id whatever order GitHub lists the checks in and
  when another appears beside it (a status `CI/lint` beside the job `lint` of `CI`). A
  producer's parameter whose name reads like a credential (`api_key`, `*token*`, `*secret*`,
  `*auth*`, …) is recorded and shown as `[redacted]`, whatever its value; the command still
  gets it. So is the value of a command's option or assignment named so, given with the name
  or after it (`--api-key=…`, `--api-key …`, `API_TOKEN=…`); the command runs as declared.
  An argument taken out as such a value still opens an option of its own: in
  `--no-auth-cache --password …` both arguments after the flag are taken out.
  A short option (`-p …`) or a credential among the plain arguments is not seen by its name.
  The redaction keeps a value out of the report, not out of git: `.fidfab-evidence.toml` is
  committed, so a credential written there as a parameter or an argument is in the
  repository's history. Declare none there; a producer that needs one is not a fit for this
  interface, which hands it none (see "No token handed over" above). What `gh` and `git` say of a
  failure is cleaned the same way before `publish` prints it or keeps it in `publish.md`, and
  before it is cut to its first 200 characters, as a commit's subject is before it is cut, and
  a producer's title as it is collected, before a row's name is cut from it: a
  cut first could part a URL's password from its `@host`, where the filter no longer takes it
  for one. The producers compare what they wrote before it is cleaned. The checkout's
  path and home directories are shortened in prose where such a path starts and ends
  (`/workspace/src` is `src`, `app/Users/models.py` and `/workspaces` stay as they are); a
  code excerpt shows the commit's lines as they are, paths included, and loses only what reads
  like a credential, and a carriage return within a line, which it shows as a space. This is a net
  for accidents in a code excerpt, not a secret scanner: the run's security review and
  personal-data audit are what look for them.
- Review comments, review threads and the steward's files are not read at all, and a record
  is cited by name and size, not quoted.

## When something fails

The summary is optional: no failure of it ends a run, changes a verification result or keeps
the steward from its work.

| What fails | What happens |
|---|---|
| The image has no `fidfab-pr-summary` | `plan` fails and the graph goes on without a summary |
| The facts cannot be collected (no merge base, say) | No summary; the stage's output says why |
| `facts.json` is not as the helper wrote it (its SHA-256 is not the one `state.json` keeps) | check, the summary from the facts alone, render and publish refuse it, so nothing is published of it; the next `plan` says `generate`, which collects them again |
| The agent fails, or twice writes a summary that does not hold | The summary from the facts alone is published, and says that no model wrote it. The second import asks the agent again, the code being the same or not (a collection and at most two tries more) |
| A producer fails, times out, or needs what is missing | Its row is `failed` or `unavailable` with the reason; a failure is always shown |
| GitHub's checks cannot be read | The report says they were not read; no row claims them |
| GitHub refuses or does not answer the artifact | The smaller page, then Markdown; where none goes, the link to the version of the same code GitHub has, else the description alone, which says where the report is kept ([Publication](#publication)) |
| The description cannot be written | The artifact stands; `publish.md` and the stage's output say so |
| GitHub's checks changed in a way the summary cannot show | The summary from the facts as they are now is published in its place until it is written anew; where even that does not hold, nothing is published as current and the section is marked out of date |
| The pull request's head has other code | Nothing published as current; the section is marked out of date |
| The pull request's base changed, or its tip cannot be fetched | The same: nothing published as current, the section marked out of date |

The stage's output and `.fidfab/summary/publish.md` say what was done and what was not. The
reports stay in `.fidfab/summary/` in every case.

## Not verified, and other limits

- No run has published this artifact on a real pull request yet. The request is the one the
  review records use, read from GitHub's OpenAPI description; a `PUT` that succeeds with
  `embedded_html` and a `commit_oid`, how the Artifacts tab shows the page (its frame, its
  size limit, light and dark), which version it lists while the head moves between two
  publications, which version the page by its number shows where the head has none, and
  whether GitHub takes a `commit_oid` other than the head's were not seen. Since the head is
  sent its version first, a refusal of the commit below it costs that commit's version
  alone. `tests/test-pr-summary.sh` tests the helper against a stub of
  `gh`. A first live check belongs on a pull request opened for that purpose.
- A person sees the tab only after enabling **Pull Request Artifacts** under **Feature
  preview**. Everyone sees the section in the description.
- Between a checkpoint push and the steward's next wait, the head is a commit the artifact
  has no version for, and GitHub lists the artifact for the head. The link in the description
  goes to the artifact by its number all the same.
- A hook's output is not kept, and a fork or a rewind seldom runs hooks: a run that ends
  there may leave the artifact tied to the commit below a last checkpoint. The next run on
  the branch publishes for its head.
- `.fidfab/summary/` is saved with every checkpoint as a git note on `origin`
  (`fidfab-state`), like the rest of `.fidfab/`: the facts, the reports and the producers'
  images are readable by whoever can read the repository's notes. Images are kept small for
  that reason, logs are never there, and the text from GitHub and the producers is cleaned
  before it is kept ([Untrusted text](#untrusted-text)). The model's `summary.json` is kept as
  it wrote it; the reports clean it. A note is not removed with the artifact: what was
  published by mistake stays readable on `origin` until `refs/notes/fidfab/<run>` is deleted
  there (`git push origin --delete refs/notes/fidfab/<run>`).
- The diagram is laid out by the helper: rows by rank, four boxes to a row, edges that skip a
  row led around the boxes. It is tidy for the twelve nodes and eighteen edges the schema
  allows, not a general graph layout, and it was checked by its geometry, not by eye in
  GitHub's viewer.
- Symbols are found by patterns for a handful of languages, in added lines only: a list of
  names to orient by, not a parse.
- The summary is written in English, from the diff and the task as the run was given it.
