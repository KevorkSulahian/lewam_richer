# Blinded calibration results

exposed calibration; delivery counts exclude any partial/failed batch artifacts; no natural-repair or generalization claim

| Session | Source | Condition | Status | Turns launched/audited | Final changed entries |
|---|---|---|---|---:|---:|
| audit_000 | X | unchanged | stopped_no_retry | 7/6 | — |
| audit_001 | — | — | not_started | 0/0 | — |
| audit_002 | — | — | not_started | 0/0 | — |
| audit_003 | — | — | not_started | 0/0 | — |

Total: 7 launches, 6 audited turns, 4 snapshot units, 8 charged episode units.

Detailed final-patch pairs, failures and counts: [summary](summary.json).

## Interpretation and readback

Turn 7 returned an explicit subscription usage-limit error. The code-mode startup
notice is not the terminal cause. The first audit was original LeWAM, unchanged;
it completed four original/current pairs (8 episodes, 2,648 simulator actions)
before stopping. No final submission was accepted. Three other audits never
started. Neither fault recovery nor natural repair was measured in this attempt.

The new JSON alias successfully dispatched requests; the earlier formatting issue
did not recur in the six completed turns. Source and input hashes verified during
closeout before API implementation changes. Raw evidence remains at
`artifacts/research_v2/calibration_live_20261110_v2`; frozen source archive at
`artifacts/research_v2/calibration_source_20261110_v2`. No automatic retry.

User preference now requires API for future runs; see
[API transition](../api_transition_20261110/README.md).
