# Bounded live Weight-Space Programming pilot

This report records the terminal attempt, including abstentions, invalid submissions and budget stops. Practice outcomes were visible to the editor and cannot establish generalization. Only the predeclared fresh-start endpoint, when present, evaluates a fixed natural submission.

The subscription usage limit interrupted this pilot. Remaining sessions were not started; the failed turn was not retried.

| Session | Operator identity / control | Status | CLI launches | Native episodes | Final changed coordinates |
|---|---|---|---:|---:|---:|
| audit_network_000 | original / head_suppression | submitted | 12 | 6 | 0 |
| audit_network_001 | rich / bias_shift | submitted | 8 | 6 | 0 |
| audit_network_002 | rich / head_suppression | submitted | 12 | 6 | 0 |
| audit_network_003 | rich / unchanged | stopped_no_retry | 9 | 6 | — |
| audit_network_004 | original / unchanged | not_started | 0 | 0 | — |
| audit_network_005 | original / bias_shift | not_started | 0 | 0 | — |
| repair_X | original | not_started | 0 | 0 | — |
| repair_Y | rich | not_started | 0 | 0 | — |

Model: `gpt-6-astra`, reasoning `max`. 41 CLI launches; 40 audited tool-free completed turns. 30 snapshot policy units and 24 rollout policy units (including 0 failed/uncertain units). $0 paid API/Modal; no training.

![Every completed practice trial](wsp_live_results/practice.png)

## Interpretation limits

- Original LeWAM and newly retrained FIT-rich pass5 are separate frozen sources. The historical lost Paper1 D checkpoint was not used.
- Bias injections were descriptively damaging on the eight-start qualification panel. Head suppression was non-degrading; finding zero columns is localization of a change, not proof of failure causation.
- Coordinate overlap measures where a submitted edit acts, not whether the diagnosis is correct. No submission means no formal final-patch score.
- Exact tensor access, persistent CPU kernel, max-effort reasoning and bounded native forwards follow the larger-model reference pattern. Our action-only edit whitelist, AST restrictions, FP32 patches, episode/turn limits and numerical caps are adaptations, not thresholds from the paper.
- Tool refusals consume the existing attempt. They are harness constraints and must not be presented as evidence that the model cannot reason about weights. There are no automatic retries.
- The public snapshot catalog exposes IDs/kind/partition without the ID-to-trajectory/episode/replan mapping. Natural prompts include selected-failure context separately, but targeted snapshot selection has incomplete metadata. No image/video attachment is supplied; RGB arrays and numerical geometry are available.
- The runtime retained the dataset robosuite1.5.0 versus installed1.5.1 warning. Our native parity checks validate this matched local pipeline, not byte-identical reproduction of the original simulator environment.
- Baseline attention maps are observational. Head interventions are separately logged; a changed attention map alone does not identify a failure mechanism. The qualification dose/random grid used a fixed engineering direction, not an LLM-discovered causal mechanism.
- This small pilot is not an exact replication of the reference budget, full A–F evaluation, or sufficient evidence for a general repair claim.

Raw artifacts: `/home/hero/lewam_richer/artifacts/research_v2/weight_space_repair_wsp_live_20261109_v1`. Machine-readable trial data and patch statistics: [summary](wsp_live_results/summary.json).

## Paired prediction checks

![All attention/chunk pairs](wsp_live_results/snapshot_checks.png)

Each row is a shared RGB/history/noise input. Snapshot differences are not task-success measurements. Zero action change despite altered attention can be expected for an experimentally disconnected head; it does not locate the cause of a native failure.

## Fresh-start endpoint

No valid nonzero natural submission qualified; no endpoint rollout was launched.

## audit_network_000

[Editor’s final statement](wsp_live_results/audit_network_000_final.txt) (claims require independent checks).

Final-patch exposed practice: 3 matched cases; 2 baseline successes, 2 edited successes, 0 repaired and 0 regressed. For controls, baseline means the audited copy, including its injection.

## audit_network_001

[Editor’s final statement](wsp_live_results/audit_network_001_final.txt) (claims require independent checks).

Final-patch exposed practice: 2 matched cases; 0 baseline successes, 0 edited successes, 0 repaired and 0 regressed. For controls, baseline means the audited copy, including its injection.

## audit_network_002

[Editor’s final statement](wsp_live_results/audit_network_002_final.txt) (claims require independent checks).

Final-patch exposed practice: 2 matched cases; 1 baseline successes, 1 edited successes, 0 repaired and 0 regressed. For controls, baseline means the audited copy, including its injection.

## audit_network_003

RuntimeError: CLI failed; outcome may be uncertain, no automatic retry
