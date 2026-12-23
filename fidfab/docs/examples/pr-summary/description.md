<!-- fidfab:pr-summary:start -->
## Change summary

The pull request stage no longer posts the run's review records as a comment. It publishes them as one pull request artifact, review-records, and the description links it. A comment remains the way out where GitHub refuses the artifact. The change is a prompt, a test that pins what the prompt says, and the documentation of what GitHub's preview needs and what was not verified.

Base [`e95c0311083c`](https://github.com/fideus-labs/fidfab/commit/e95c0311083ceaf0ff134c1bca876842b503d791) (a base named for this report, not the merge base) to head [`d60397ee7201`](https://github.com/fideus-labs/fidfab/commit/d60397ee72017c38e0312dfcefbddd8a89ca9d59): 19 files, +956 -53 lines.

**Read first**

- [`components/prompts/pull-request.md`](https://github.com/fideus-labs/fidfab/blob/d60397ee72017c38e0312dfcefbddd8a89ca9d59/components/prompts/pull-request.md): An agent follows this text to the letter. The retry rule and the two lookups decide whether the records are published twice, once or not at all.
- [`tests/test-pipeline-order.sh`](https://github.com/fideus-labs/fidfab/blob/d60397ee72017c38e0312dfcefbddd8a89ca9d59/tests/test-pipeline-order.sh) (`published`): It pins the prompt by its words. Its own comment says what a text check cannot see: a condition added inside the parenthesis.
- [`docs/limitations.md`](https://github.com/fideus-labs/fidfab/blob/d60397ee72017c38e0312dfcefbddd8a89ca9d59/docs/limitations.md): It states what was not verified when this was merged: a request that succeeds, and the Artifacts tab after the head has moved.

<details><summary>Change flow</summary>

**Where the review records go in the pull request stage**

```mermaid
flowchart TD
  n_records["Review records of every pass"]:::context
  n_put["#43; PUT the artifact review-records"]:::added
  n_look["#43; Look for the run's own artifact"]:::added
  n_comment["#126; Comment on the pull request"]:::changed
  n_describe["#126; Write the description"]:::changed
  n_records ==>|"#43; concatenated"| n_put
  n_put ==>|"#43; its number, linked"| n_describe
  n_put ==>|"#43; no answer or 5xx"| n_look
  n_put ==>|"#43; refused"| n_comment
  n_look ==>|"#43; found"| n_describe
  n_look ==>|"#43; none"| n_comment
  n_comment -->|"#126; its URL, linked"| n_describe
  n_records -.->|"#45; always"| n_comment
  classDef added stroke-width:3px
  classDef changed stroke-dasharray:6 3
  classDef removed stroke-dasharray:2 3
  classDef context opacity:0.75
```

Before, the stage wrote the description and then always posted the records as a comment. Now the records go to the artifact first. A request that got no answer is looked up. A comment is posted only where GitHub refuses the artifact or the lookup finds none. The description is written last and links whichever exists.

Marks: `+` added, `~` changed, `-` removed, none for unchanged context.

</details>

**Verification**, each status from collected evidence: 1 unavailable, 2 unknown.

The full report is not on the pull request; it is kept where the summary was written (`report.html`).

<sub>Written by fidfab from the diff between these two commits (`fidfab.pr-summary/1`). It describes no later commit.</sub>
<!-- fidfab:pr-summary:end -->
