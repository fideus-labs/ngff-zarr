# Findings

- Fabro's checkpoint push is a plain push of whatever the branch holds. While a refused commit is
  on the branch GitHub rejects it, so the gate's branch is safe from it; once the rewrite is on the
  branch, nothing holds it back.
- An agent's commits and Fabro's checkpoints have the same author, and several can be of one second.
- `--force-with-lease=<branch>:` with nothing after the colon means that the branch must not exist,
  so a missing record of the commit fails the push instead of dropping the lease.
- GNU `mv` (coreutils 9.7) refuses two names that are links to one file ("are the same file") and
  removes neither. The status check finds the two so after a cut between `ln` and `mv`, so it asks
  `-ef` before it moves.
- The test's stand-in for GitHub refuses workflow files by a receive hook, which an earlier test of
  the file turns off. A test after it that needs the refusal turns it on again.
