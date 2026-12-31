# Findings

- `git log A...B -- <path>` applies the path to both sides, so a listing by a path on one side alone
  takes two commands.
- A commit here that changes workflow files alone cannot be told from a copy an amend left so: its date
  and author are the same as those of any other commit of its second. That is why the reverse case is
  a documented limit.
