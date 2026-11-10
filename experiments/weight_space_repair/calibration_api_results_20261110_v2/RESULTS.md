# Blinded calibration results

exposed calibration; delivery counts exclude any partial/failed batch artifacts; no natural-repair or generalization claim

| Session | Source | Condition | Status | Turns launched/audited | Final changed entries |
|---|---|---|---|---:|---:|
| audit_002 | Y | unchanged | submitted | 8/8 | 0 |
| audit_003 | Y | bias_shift | submitted | 10/10 | 1 |

Total: 18 launches, 18 audited turns, 16 snapshot units, 16 charged episode units.

Detailed final-patch pairs, failures and counts: [summary](summary.json).

## Findings and limits

The phase-corrected direct API continuation finished both rich-model audits in
1,410.20 seconds. All18 turns completed and both final submissions passed paired
validation. Sources/inputs verified unchanged.16 native policy episodes delivered
4,211 simulator actions;16 snapshot units.128 scoped tests passed before launch.

| Rich audit | Bias x value | Practice success before → after | Changed entries |
|---|---:|---:|---:|
| Unchanged control | 0.0725404099 → same | 2/4 → 2/4 | 0 |
| Injected +0.25 bias | 0.3225404024 → −0.0132943941 | 1/4 → 3/4 | 1 |

The editor identified the injected coordinate and replaced its value with the
median of the other six output-bias components. This is not the known inverse:
the submitted value is about −0.0858348 below the clean value. It repaired two
paired failures, preserved one success (26 additional steps), and left one failure.
All cases were exposed practice cases. No generalization, exact fault inversion,
natural-checkpoint repair, or causal explanation of fine-tuning differences is
established. There were no strength sweeps or matched random-edit controls.

Across the same four starts, clean rich outcomes were S,S,F,F; damaged rich were
S,F,F,F; edited damaged rich were S,S,F,S. Thus one transition restores a success
lost under injection and one improves a case that also failed clean. This is an
interesting calibration observation requiring independent confirmation, not a
natural-repair result. The fixed bias was a single intervention, not fitted.

Original-source audits remain incomplete: first stopped on an adapter bug, second
was interrupted by the operator. They were not repeated. Consequently these data
do not support an original-versus-rich editor-performance comparison.

## Resource accounting and next work

The experiment used direct OpenAI Responses API, Astra/max, with no subscription
calls.20 total API calls were dispatched across both attempts:19 completed,1
interrupted with unknown provider completion. Conservative aggregate accounting
is $44.1618 including a retained $27.45 interrupted-call reservation. This is not
an invoice. Scope is terminal; no automatic retry or further launch.

Next: reconcile provider billing for the interrupted request; preregister a
separate independent calibration/confirmation scope and matched original/rich
comparison before making paper claims. Keep sealed starts closed until that
contract is frozen. No remaining reservation authorizes additional spending.

Raw artifacts: artifacts/research_v2/calibration_api_20261110_v2. Frozen source:
artifacts/research_v2/calibration_source_api_20261110_v2. See readback.json and
individual saved final explanations for evidence and model-reported limitations.
