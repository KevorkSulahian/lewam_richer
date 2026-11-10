# Blinded calibration results

exposed calibration; delivery counts exclude any partial/failed batch artifacts; no natural-repair or generalization claim

| Session | Source | Condition | Status | Turns launched/audited | Final changed entries |
|---|---|---|---|---:|---:|
| audit_100 | X | bias_shift | stopped_no_retry | 11/11 | — |
| audit_101 | X | unchanged | submitted | 8/8 | 0 |

Total: 19 launches, 19 audited turns, 10 snapshot units, 16 charged episode units.

Detailed final-patch pairs, failures and counts: [summary](summary.json).

## Scientific interpretation and admission failure

The two audits finished in1097.15 seconds.19 completed direct API calls,16 native
practice episodes/5122 simulator actions,10 snapshot units. Conservative usage
accounting:$16.16 under the new$50 ceiling; this is not an invoice. No subscription
calls, training, retries, or independent episodes occurred. Source/input hashes
verified before closeout. All partial/refused actions remain in raw receipts.

Fault audit100 localized action_out.1.bias[0]=1.072414 and tested setting it to0.
The clean scalar is about0.072414, so this is not exact inversion. On3 paired
practice starts: one repair, one regression, one persistent failure;1/3 successes
for both damaged and candidate policies. The LLM withdrew the candidate and
reverted to damaged weights instead of tuning further. This supports coordinate
localization but provides no net practice improvement or retained repair.

After rollback it checked paired snapshots only. Those do not satisfy the frozen
requirement of native paired rollouts on2 distinct cases for the CURRENT patch.
All8 episode-policy units were already consumed. Therefore the final attempted
unchanged submission was correctly rejected. Do not relabel it valid based on
candidate rollouts or snapshot parity. Two earlier kernel refusals/errors were
retained (__name__ access and missing math import); neither was silently retried.

Healthy audit101 made0 edits and validated the unchanged policy on4 native pairs
before submitting. It appropriately abstained, without establishing defect freedom.

The independent panel was skipped because the fault session had no valid final.
Its8 fixed seed identities remain unexecuted. No result can be claimed on them.
Raw evidence:artifacts/research_v2/qualified_blind_test_20261110_v1.

## Next decision

Close this two-audit scope. A prospective new condition could reserve final
validation units explicitly in the prompt/admission policy so exploration cannot
exhaust them before rollback; preserve this attempt as invalid. That interface
change would not make the tested candidate beneficial: it still exchanged a repair
for a regression. Alternatives are a separately budgeted replicated calibration,
a causal event-local rescue study, or the bounded negative-result report path.
No additional API spend or simulator run is automatically authorized.
