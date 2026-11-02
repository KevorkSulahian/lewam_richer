# Offline teacher-information diagnostic — complete

**No privileged-information arm passed the fixed improvement screen.** Longer observable history beats the short-history ridge, but previous-action persistence has the lowest error. This is action readout accuracy, not robot task success.

| Input / baseline | Evaluation episode-mean standardized action MSE |
|---|---:|
| Two-frame keypoint coordinates | 2.1695 |
| Current +8past frames,8past executed commands | 0.5313 |
| Long observable +privileged physical state | 0.6585 |
| Long observable +pre-action teacher memory | 0.4710 |
| Long observable +both privileged blocks | 0.5904 |
| Previous executed action (persistence) | 0.2896 |

Lower is better. One error per episode is computed first, then averaged equally across9evaluation episodes. Both0.5313and0.4710are worse than persistence0.2896; do not report the memory arm as the best available predictor.

| Comparison (positive =lower error) | Absolute reduction | Relative reduction | Paired95% episode interval | Pass |
|---|---:|---:|---:|---|
| physical vs observable | -0.1272 | -23.9% | [-0.2348,-0.0334] | No |
| memory vs observable | +0.0602 | +11.3% | [-0.0942,+0.2591] | No |
| both vs observable | -0.0591 | -11.1% | [-0.3089,+0.1434] | No |
| both vs physical | +0.0681 | +10.3% | [-0.0969,+0.2293] | No |
| both vs memory | -0.1194 | -25.3% | [-0.2552,-0.0175] | No |
| long vs short | +1.6383 | +75.5% | [+0.4142,+3.4109] | Yes |
| observable vs persistence | -0.2416 | -83.4% | [-0.5970,+0.0034] | No |

![Diagnostic error and uncertainty](teacher_gap_results/overview.png)

## What this resolves

The memory arm improves the learned observable baseline by11.3%on the point estimate, but its absolute-reduction interval crosses zero. Memory beyond physical state likewise fails:10.3%point reduction, interval crossing zero. Physical state worsens this selected linear readout both with and without memory. That does not establish that physical information is intrinsically harmful: finite data, linear expressiveness, feature scaling and regularization can make a larger input set generalize worse.

Long observable history reduces error75.5%relative to the short ridge. It adds both past images and executed commands, so this does not isolate a visual-history effect. Persistence still wins on the point estimate; this diagnostic does not establish a need for a larger/recurrent policy or overturn the earlier negative action-history policy pilot.

The declared privileged-block screen compares against the development-selected learned observable baseline. Persistence is an additional causal observable control and is stronger here; no privileged-information improvement should be claimed against that control.

## Method and coverage

All5208pairs from45original-FIT episodes were used in the frozen27/9/9episode diagnostic split:3781fit,584development and843evaluation rows. This failed collection was never used for policy training. The records were already explored before split creation, so this is not fresh confirmation and does not touch the original sealed audit.

Native64keypoint expected coordinates per image were extracted from the frozen source in eval mode, not unpooled keypoint maps. Short input uses t−1,t; long input t−8…t plus commands t−8…t−1. Both use649observable slots with masks. State adds44current simulator values excluding clock; before-action memory adds63phase/timer/target/missing-mask values. All ridge arms have756slots; unused blocks are zero. No current/future executed command, post-state, success-after-action or teacher-memory-after-action is a feature.

Normalizers and ridge fits use equal mass per fit episode. The objective is weighted mean squared error plus alpha times squared coefficient norm, with an unpenalized intercept. Penalties{0.01,1,100}were selected solely on development episode error:100for short,0.01for every other learned arm. Long was selected before evaluation. All candidate development results and final predictions are saved. Coefficient selection is not repeated after evaluation.

Every evaluation phase and grasp/lift bin occurs in fit, but coverage shifts strongly: fit carry195rows versus evaluation294; secure-lift124versus6. Some evaluation episodes have only3or6teacher records. This increases sensitivity despite episode weighting. Release/retreat have no recorded before-action examples. Per-dimension errors, phase/bin scores, every episode and coverage counts are retained in the machine-readable report.

Intervals use10000paired episode bootstrap replicates, seed20261102, and only9evaluation episodes. They are exploratory, conditional and unadjusted for multiple contrasts; no independence assumption is made for action rows. More expressive readouts, better visual features or unseen controller regimes remain untested.

## Integrity and decision

Extraction completed in18.23s; readouts/selection/scoring in0.89s. Encoder weights/buffers were unchanged. No policy optimizer updates, simulator actions, new collection or paid jobs. Saved predictions, fitted normalizers, chosen development scores and all7evaluation scores were independently reconstructed. Raw inputs match the prior artifact manifest.

**Close this linear oracle diagnostic without another penalty/feature sweep.** It does not identify a reliable incremental memory/state explanation for the negative policy results. Proceed with the submission package; do not launch larger models or train on the failed collection based on this result. A future research proposal would need a separate justification and contract, not a favorable re-analysis of these9episodes.

[Contract](TEACHER_GAP_CONTRACT.json) · [Scores, per-episode and strata](teacher_gap_results/summary.json) · [All development candidates](teacher_gap_results/selection.json) · [Independent verification](teacher_gap_results/validation.json). Full arrays/parameters/predictions: workspace artifacts/research_v2/teacher_gap_execution_v1.
