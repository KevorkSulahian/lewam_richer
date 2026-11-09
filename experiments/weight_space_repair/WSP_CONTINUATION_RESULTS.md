# Bounded live Weight-Space Programming pilot

This report records the terminal attempt, including abstentions, invalid submissions and budget stops. Practice outcomes were visible to the editor and cannot establish generalization. Only the predeclared fresh-start endpoint, when present, evaluates a fixed natural submission.

Terminal receipt: `bounded_pilot_finished`.

| Session | Operator identity / control | Status | CLI launches | Episode units charged | Final changed coordinates |
|---|---|---|---:|---:|---:|
| audit_network_004 | original / unchanged | stopped_no_retry | 2 | 2 | — |
| audit_network_005 | original / bias_shift | stopped_no_retry | 2 | 2 | — |
| repair_X | original | stopped_no_retry | 2 | 2 | — |
| repair_Y | rich | stopped_no_retry | 1 | 2 | — |

Model: `gpt-6-astra`, reasoning `max`. 7 CLI launches; 7 audited tool-free completed turns. 0 snapshot policy units and 8 rollout policy units (including 8 failed/uncertain units). $0 paid API/Modal; no training.

![Every completed practice trial](wsp_continuation_results/practice.png)

## Interpretation limits

- Original LeWAM and newly retrained FIT-rich pass5 are separate frozen sources. The historical lost Paper1 D checkpoint was not used.
- Bias injections were descriptively damaging on the eight-start qualification panel. Head suppression was non-degrading; finding zero columns is localization of a change, not proof of failure causation.
- Coordinate overlap measures where a submitted edit acts, not whether the diagnosis is correct. No submission means no formal final-patch score.
- Exact tensor access, persistent CPU kernel, max-effort reasoning and bounded native forwards follow the larger-model reference pattern. Our action-only edit whitelist, AST restrictions, FP32 patches, episode/turn limits and numerical caps are adaptations, not thresholds from the paper.
- Tool refusals consume the existing attempt. They are harness constraints and must not be presented as evidence that the model cannot reason about weights. There are no automatic retries.
- This segment uses the amended v5 neutral snapshot/episode/replan index and explicit existing API restrictions. Its audits must not be pooled with v4 as identical prompts. No image/video attachment is supplied; RGB arrays and numerical geometry are available.
- The runtime retained the dataset robosuite1.5.0 versus installed1.5.1 warning. Our native parity checks validate this matched local pipeline, not byte-identical reproduction of the original simulator environment.
- Baseline attention maps are observational. Head interventions are separately logged; a changed attention map alone does not identify a failure mechanism. The qualification dose/random grid used a fixed engineering direction, not an LLM-discovered causal mechanism.
- This small pilot is not an exact replication of the reference budget, full A–F evaluation, or sufficient evidence for a general repair claim.

Raw artifacts: `/home/hero/lewam_richer/artifacts/research_v2/weight_space_repair_wsp_continuation_20261109_v1`. Machine-readable trial data and patch statistics: [summary](wsp_continuation_results/summary.json).

## Runtime stops

1 completed native episodes and 4 saved partial episodes are visible in this segment. Whole failed batches remain conservatively charged; requested but undispatched cases are not completed episodes. A completed outcome inside an interrupted batch is marked operator-only and was not delivered to the editor.

![Saved timeout prefixes](wsp_continuation_results/timeouts.png)

The 90-second episode cap stopped these runs before the 400-action horizon. These are engineering failures, not task failures or negative repair results.

Saved-prefix replay audit: 4 prefixes; all byte-exact against their prior full references: True. No new inference. This does not validate a proposed larger deadline.

## Fresh-start endpoint

No valid nonzero natural submission qualified; no endpoint rollout was launched.

## audit_network_004

TimeoutError: rollout wall-time cap reached

## audit_network_005

TimeoutError: rollout wall-time cap reached

## repair_X

TimeoutError: rollout wall-time cap reached

## repair_Y

TimeoutError: rollout wall-time cap reached
