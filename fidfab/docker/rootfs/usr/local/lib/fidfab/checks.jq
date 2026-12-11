# checks.jq — how an entry of a pull request's statusCheckRollup (gh pr view --json) counts.
# Load with: jq -L <dir> 'include "checks"; ...'
#
# fidfab-pr-status routes the steward on these counts and fidfab-pr-wait ends its wait on them:
# were they to count apart, the wait would go on where the status sends the steward to work.
# Every entry counts, a run that a later one of the same name replaced too (gh pr checks leaves
# those out). Check runs carry status and conclusion; legacy commit statuses (StatusContext)
# only state.
def failed: (.conclusion // .state // "") | ascii_upcase
  | IN("FAILURE", "TIMED_OUT", "CANCELLED", "ACTION_REQUIRED", "STARTUP_FAILURE", "ERROR");
def pending: (.status // "COMPLETED") != "COMPLETED"
  or ((.conclusion // "") == "" and ((.state // "") | ascii_upcase | IN("PENDING", "EXPECTED")));
