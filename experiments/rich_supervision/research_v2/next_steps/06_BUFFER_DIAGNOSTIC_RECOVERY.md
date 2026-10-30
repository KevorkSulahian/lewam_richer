# Recovery proposal for the interrupted buffer diagnostic

Status: proposed, not authorized or launched. The [partial result](../PROJECTOR_BUFFER_RESULTS_REPORT.md) closes the original attempt as incomplete. Its no-retry contract remains unchanged.

## Preserve completed work

- Original ordinary: all 48 cases are complete and scored; reuse them without rerunning.
- Original rich: cases 000–039 have complete, verified artifacts; preserve and reuse all 40.
- Original rich case 040 has an intent and incomplete video, but no outcome or trace. Its executed-step count is unknown. Preserve this directory as an interrupted attempt.
- Original rich cases 041–047 and both history arms have not run.

## Exact possible recovery scope

At most **104 additional case attempts**: eight original-rich cases (040–047), plus 48 history-ordinary and 48 history-rich cases. Case 040 is an explicit retry, which requires a new authorization superseding the old no-retry limit for that case only. Do not rerun any of the 88 completed cases. Keep all source/parent/derived hashes and the existing case definitions unchanged.

Before execution:

1. Establish and verify a persistent supervisor with immutable launch receipts, heartbeat, process identity, exit-code recording and bounded shutdown. Its survival beyond the launching interaction must be demonstrated with a synthetic process, not extra simulator actions. The prior termination reason is unknown; do not assume a particular supervisor fixes an unproven cause.
2. Implement a manifest-driven case runner that refuses existing completed cases, records the interrupted attempt as the parent of retry 040, and writes only to a new recovery directory. Test that completed and partial artifacts cannot be overwritten, a failed case stops dependents, and a second launch cannot duplicate owned work.
3. Freeze a new machine-readable recovery contract with 104 maximum attempts, zero training, zero paid spend, local execution only, 50 GiB free-space minimum, at most 60 minutes per recovery arm plus 10 minutes shutdown grace, and no additional retries or expansion. Obtain explicit authorization of that concrete recovery scope before any simulator call.
4. Aggregate the original 88 outcomes and the new outcomes by exact episode/flow-seed identity. Require 48 unique cases per arm and matching checkpoint hashes. Keep attempt history and origin paths visible. Report all arms and paired episode-grouped intervals; partial arms still receive no full-arm score.

The known completed result is negative for source-buffer restoration in the original ordinary arm. Completing the other arms would resolve the interrupted mechanism comparison, not establish that larger architectures or a different training recipe would work. No model promotion or fresh-confirmation claim follows from this recovery alone.
