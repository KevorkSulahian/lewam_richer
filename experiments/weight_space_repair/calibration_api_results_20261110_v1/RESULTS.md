# Blinded calibration results

exposed calibration; delivery counts exclude any partial/failed batch artifacts; no natural-repair or generalization claim

| Session | Source | Condition | Status | Turns launched/audited | Final changed entries |
|---|---|---|---|---:|---:|
| audit_000 | X | unchanged | stopped_no_retry | 1/1 | — |
| audit_001 | X | bias_shift | stopped_no_retry | 1/0 | — |
| audit_002 | — | — | not_started | 0/0 | — |
| audit_003 | — | — | not_started | 0/0 | — |

Total: 2 launches, 1 audited turns, 0 snapshot units, 0 charged episode units.

Detailed final-patch pairs, failures and counts: [summary](summary.json).

## Infrastructure diagnosis

The first response contained distinct commentary and final_answer messages.
The adapter incorrectly concatenated them, causing a multiple-action parse stop.
This is a harness failure, not evidence of model inability or failed weight repair.
The second call was interrupted by the operator once the shared bug was identified;
its provider completion/billing is unknown and its full $27.45 reservation remains.
Zero kernel cells or native episodes executed. Two rich audits never started.

Conservative accounting: $0.6079 for the completed call plus $27.45 for the
ambiguous request, total $28.0579; not an invoice. No repeated calls. Source/input
hashes verified before the fix. The saved final-answer block now parses offline;
see phase_replay.json. All 128 scoped tests pass. Raw evidence is retained under
artifacts/research_v2/calibration_api_20261110_v1.

Only the two never-started rich audits continue under a new frozen source contract,
with a $71.9421 ceiling so aggregate accounting remains within the approved $100.
The stopped original-source audits remain incomplete and cannot support a matched
original/rich comparison. No silent retry or historical reclassification.
