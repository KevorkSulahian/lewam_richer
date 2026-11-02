# Final saved-failure and correction-coverage audit

**Complete; descriptive evidence, not a causal diagnosis.** No new training experiment is justified by this audit alone. The fresh candidate was **ordinary-only**, so its21 gains/27 regressions cannot demonstrate a corrective-supervision tradeoff. The historical negative results and fresh148/200versus142/200comparison remain unchanged.

![Saved-data overview](fresh_failure_coverage_results/overview.png)

## 1. What failed

All 110 failed rollouts were restored from saved states, plus the 48 successful counterparts in discordant pairs. The31 both-failure starts contribute62 rollouts. All 121 both-success pairs remain in the action comparison but need no failure classification. The existing native-grasp/peg/retreat stage rules were reused; they are observed trajectory stages, not inferred root causes.

| Observed failure stage | Frozen failure in 21 gains | Candidate failure in 27losses | Both-fail rollouts |
|---|---:|---:|---:|
| Raised and approached peg; unfinished | 8 | 8 | 11 |
| Lost hold and returned low, away from peg | 1 | 1 | 6 |
| Raised; never reached peg window | 0 | 2 | 0 |
| Finger contact; no 4 cm raise | 6 | 8 | 14 |
| No sustained grasp or 4 cm raise | 6 | 8 | 31 |

Moving the raise threshold from 4 cm to2 cm changes4/110 tags;6 cm changes1/110. Every failed rollout exhausted400 actions. This is a timeout definition, not evidence that extending the horizon solves it. Native peg-region checks do not prove precise insertion/alignment causality.

## 2. Are actions less smooth?

Compare each paired rollout's identical-length prefix, up to100 actions. Translation values are mean Euclidean changes in the three executed control-command coordinates, **not physical jerk or proven instability**. Outcome-conditioned groups are selected post hoc; no causal or significance claim is made.

| Group | Pairs | Frozen command change | Candidate command change | Paired difference |
|---|---:|---:|---:|---:|
| gain | 21 | 0.1979 | 0.1837 | -0.0143 |
| loss | 27 | 0.1867 | 0.1783 | -0.0084 |
| both_fail | 31 | 0.1825 | 0.1712 | -0.0114 |
| both_success | 121 | 0.1866 | 0.1791 | -0.0075 |
| all | 200 | 0.1872 | 0.1782 | -0.0089 |

Rotation changes and gripper sign transitions are retained in the summary. Different visited states and successful early stopping limit interpretation even with matched prefix lengths.

## 3. Does the correction corpus reach these physical stages?

Audit all 113 FIT correction traces from 68 source episodes, all 7,791eligible action starts—not merely the earlier490-row sample. These are successful controller continuations selected for prior rich pilots. They were **not used to train the ordinary-only candidate**.

| Physical stage | Action starts | Traces containing stage | Source episodes containing stage |
|---|---:|---:|---:|
| ungrasped | 2345 | 113 | 68 |
| grasped | 1265 | 113 | 68 |
| raised | 3210 | 113 | 68 |
| placed | 971 | 113 | 68 |

Presence of a stage does not show that the corrections teach its difficult failure modes. To make a stronger descriptive check, compare up to20evenly spaced post-action states per failed rollout with same-stage FIT correction starts. Eight physical coordinates encode nut-to-peg XYZ, hand-to-nut XYZ, tilt and symmetry-aware yaw. A match requires every difference to be within3 cm or15 degrees; half/double tolerance is shown. These tolerances were fixed before extraction, not selected to favor coverage.

| Failed group | Rollouts | Half tolerance | Fixed tolerance | Double tolerance |
|---|---:|---:|---:|---:|
| gain | 21 | 9.5% | 22.9% | 48.1% |
| loss | 27 | 6.9% | 29.4% | 65.6% |
| both_fail | 62 | 6.5% | 25.9% | 52.2% |
| all | 110 | 7.1% | 26.2% | 54.7% |

Percentages are means of each rollout's covered-state fraction, giving each rollout equal weight. This is physical-neighbor support, **not** an effective sample-size estimate, action-quality test or proof of visual similarity. Velocity, contact dynamics, teacher memory and the correct recovery action can differ. Broad support is insufficient evidence of useful supervision; low support is insufficient evidence that a new dataset would fix learning.

## 4. Decision on the conditional experiment

No new fit, coefficient sweep, policy selector or extra confirmation is launched. The audit does not identify a new causal correction mechanism that avoids the previously tested preservation/encoder-lock/weight/spatial approaches. A selector trained or chosen using these outcome labels would be post-hoc model selection, not the missing solution.

The fresh200 starts are now also used diagnostically. Preserve the already locked confirmation result, but do not reuse this panel as untouched confirmation for a new method. A future project would need a concrete distinct intervention, a development-only gate, independent training seeds for a method claim, and another fresh confirmation set. For this paper, close the experiment campaign and submit the bounded negative result.

## Evidence and validation

All 158restored rollout terminal success labels match their recorded outcomes.24 preselected endpoint render comparisons passed: medianRGBMAE=2.258/255, fraction below8=1.000. Euler-state restoration preserves saved generalized state. All source trace hashes matched; all 113 correction traces were verified against the FIT inventory. No policy inference, simulator action, paid job or new rollout occurred.

All 48discordant pairs have endpoint contact sheets: [1](fresh_failure_coverage_results/endpoints_1.png) · [2](fresh_failure_coverage_results/endpoints_2.png) · [3](fresh_failure_coverage_results/endpoints_3.png) · [4](fresh_failure_coverage_results/endpoints_4.png) · [5](fresh_failure_coverage_results/endpoints_5.png) · [6](fresh_failure_coverage_results/endpoints_6.png)

Endpoint sheets show recorded final frames, not complete motion or independent human annotations. Native stage reconstruction uses the complete saved trajectory. Full original videos remain in workspace artifacts/research_v2/fresh_checkpoint_confirmation_v1/evaluations/.

[Summary](fresh_failure_coverage_results/summary.json) · [Every audited rollout](fresh_failure_coverage_results/rollouts.json) · [Every correction trace](fresh_failure_coverage_results/correction_rows.json) · [All physical-neighbor matches](fresh_failure_coverage_results/coverage_matches.json). Bulky restored features and audit design are in workspace artifacts/research_v2/fresh_failure_coverage_v1. Reproduce with scripts/rich/audit_fresh_failure_coverage.py and scripts/rich/report_fresh_failure_coverage.py; do not overwrite completed evidence.

## Successful-counterpart control and final interpretation

Low failure coverage alone lacks a successful control. After observing it, we added a **post-hoc** comparison using already extracted states, without changing the original tolerances: the same 20 sample indices within the first 100 actions for both policies in all 48 discordant pairs. This avoids comparing a 400-action failure prefix with a shorter success trajectory.

At the fixed tolerance, mean coverage is **54.6% in successful counterparts versus 44.1% in failed counterparts**. Half tolerance gives 14.2% versus 10.3%; double tolerance gives 90.0% versus 85.0%. Coverage is therefore imperfect even for successes and strongly tolerance-dependent. The association does not establish whether unfamiliar states cause failure or unsuccessful behavior visits unfamiliar states.

The descriptive findings leave a distribution-mismatch hypothesis open. They do not identify a missing physical stage (all four appear in every source episode), a simple jitter fix (candidate command changes are lower in both gains and losses), or a distinct validated intervention. I recommend closing this paper's experiment campaign rather than launching another speculative fit. This is a research-priority judgment, not proof that improvement is impossible.

If pursued as a separate future project, the narrow next question would be whether a frozen teacher can reliably provide recovery corrections from **new native-factory TRAIN starts**, with retained failures and an independent qualification gate before any training. Existing failed collection remains failed. Neither these 200 analyzed starts nor their outcomes may become training data or untouched confirmation.

[Successful-counterpart control, all paired values](fresh_failure_coverage_results/successful_counterpart_control.json).

Additional correction-render spot check: 12 saved frames from the first six FIT traces matched reconstructed frames with median RGB error 0.817/255; this is a sample check, not a pixel audit of all correction states. FIT/development/audit disjointness passed; 25 nearest-neighbor distances were independently checked by brute force. The overview and all six endpoint sheets were visually inspected. [Validation receipt](fresh_failure_coverage_results/validation.json).
