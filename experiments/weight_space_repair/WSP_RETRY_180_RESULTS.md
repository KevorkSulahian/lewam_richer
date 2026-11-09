# Qualified 180-second retry: measured negative edit results

Both natural-repair sessions completed correctly. Each tested a nonzero edit,
found no repaired failure, reverted it, and submitted a validated empty patch.
**No successful weight-space repair was demonstrated in these bounded attempts.**
The earlier runtime problem did not stop either session.

| Source | Native-tested temporary candidate | Failed selection case | Successful control | Final submission |
|---|---|---|---|---|
| Original frozen LeWAM (`9a4b1e2971ef`) | Attenuate8 final-MLP features;1,536 weights | Case000 remained failed | Case001 remained successful | Unchanged |
| New FIT-rich s7/pass5 (`8c48940543f5`) | Gripper-channel flow-output bias+0.25;1 weight | Case002 remained failed; lifting/grasping progress worsened | Case001 remained successful | Unchanged |

Each nonzero candidate repaired0 cases and regressed0 previously successful cases
on its two selected practice starts. These selected examples are not an independent
success-rate estimate. Both restored final patches were subsequently validated on
two separate paired practice starts; their saved trajectories matched the source.

The hypotheses differed: persistent closing after loss of grasp for the original,
and brief opening during attempted lifting for FIT-rich. Different selected cases
and one attempt per source prevent attributing this difference to fine-tuning.
Neither proposed failure mechanism was established as the cause.

The timing check completed400 actions for each source (39.08s original,38.17s
FIT-rich), reproducing the prior full traces byte for byte before the new LLM calls.
The retry used180-second episode caps. The native final evaluator was also given
an adequate total-time allowance, but both fresh-start evaluations correctly
skipped because the final patches were empty. The locked eight starts remain unopened.

The following generated receipt preserves all trials and editor statements.


This report records the terminal attempt, including abstentions, invalid submissions and budget stops. Practice outcomes were visible to the editor and cannot establish generalization. Only the predeclared fresh-start endpoint, when present, evaluates a fixed natural submission.

Terminal receipt: `bounded_pilot_finished`.

| Session | Operator identity / control | Status | CLI launches | Episode units charged | Final changed coordinates |
|---|---|---|---:|---:|---:|
| repair_X | original | submitted | 17 | 8 | 0 |
| repair_Y | rich | submitted | 17 | 8 | 0 |

Model: `gpt-6-astra`, reasoning `max`. 34 CLI launches; 34 audited tool-free completed turns. 64 snapshot policy units and 16 rollout policy units (including 0 failed/uncertain units). $0 paid API/Modal; no training.

![Every completed practice trial](wsp_retry180_results/practice.png)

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

Raw artifacts: `/home/hero/lewam_richer/artifacts/research_v2/weight_space_repair_wsp_retry180_20261109_v1`. Machine-readable trial data and patch statistics: [summary](wsp_retry180_results/summary.json).

## Fresh-start endpoint

No valid nonzero natural submission qualified; no endpoint rollout was launched.

## repair_X

[Editor’s final statement](wsp_retry180_results/repair_X_final.txt) (claims require independent checks).

Final-patch exposed practice: 2 matched cases; 1 baseline successes, 1 edited successes, 0 repaired and 0 regressed. For controls, baseline means the audited copy, including its injection.

## repair_Y

[Editor’s final statement](wsp_retry180_results/repair_Y_final.txt) (claims require independent checks).

Final-patch exposed practice: 2 matched cases; 1 baseline successes, 1 edited successes, 0 repaired and 0 regressed. For controls, baseline means the audited copy, including its injection.

## Candidate strengths and controls

Original: half/full attenuation of the same8 MLP output columns, plus a seeded
random output-space perturbation on those exact columns with matching per-column
norms. Rows turn0007/0009/0011 show half/full/random respectively. Only full
attenuation was selected for native testing.

![Original candidate probes](wsp_retry180_results/candidate_analysis/repair_X.png)

FIT-rich: gripper flow-output bias offsets+0.25,+0.50 and−0.25; the opposite-sign
control matches the support and norm of+0.25. It is a directional control, not a
random perturbation. Rows turn0007/0009/0011 follow that order. Only+0.25 was selected
for native testing. Feature-ranking and snapshot-selection thresholds were LLM
heuristics, not thresholds from the specification or WSP paper.

![FIT-rich candidate probes](wsp_retry180_results/candidate_analysis/repair_Y.png)

All48 edited snapshot comparisons use byte-identical encoded histories, padding,
noise and RGB. Reported command differences include normalization and clipping;
prediction drift and dose response are not task-success measurements. T0/T1 label
neutral saved trajectory sets; E labels the episode and t the actual replan step.

## Actual native behavior of the rejected edits

![Original native candidate](wsp_retry180_results/candidate_analysis/repair_X_episode_000_native.png)

![FIT-rich native candidate](wsp_retry180_results/candidate_analysis/repair_Y_episode_002_native.png)

For FIT-rich, the maximum recorded post-action nut displacement from its initial
height changed from+11.52cm to−1.17cm on the failed case; the descriptive category
changed from losing a lifted nut to contact without raising it. This is worse
progress despite unchanged binary failure. Source and candidate share the start
and noise schedule, but their later states diverge, so these curves do not isolate
the causal effect of a single opening event. A positive flow-output bias is not a
constant positive shift of the eventual closed-loop gripper command.

Both candidates and all controls remain archived. No rejected edit was promoted
to a repair, no final-case outcome was used for selection, and no training or
paid API/Modal job was used. The full reference budget, matched A–F baselines and
independent confirmation remain unexecuted.
