# Frozen local bottleneck experiment

User authorization 2026-11-12: “ok lets do them,” following failure separation → bounded oracle correction → pre-action observability → conditional compilation. No paid/API/subscription work. All older scopes remain closed.

## Saved-data separation

`separation.json` includes all 32 discovery source trajectories and all 120 completed transport interventions, with verified stage hashes. These are 152 trajectories but only 16 physical starts. Among original source failures: 3 transport-grasp-loss, 2 held-near-peg unfinished, 1 no raised grasp. Rich: 3 transport-grasp-loss, 1 held-near-peg unfinished, 1 no raised grasp. Categories describe observed stages, not causal mechanisms. Thresholds are ours, exploratory, and the analysis is not an independent result.

## New FIT scope, frozen before outcomes

16 fresh factory starts, allocated prospectively to FIT; first 8 used for diagnostic probe fitting and last 8 for probe assessment. Both original and retrained-rich checkpoints, one fixed flow draw each. Exclude known saved starts and all demonstration initial-state hashes; no replacement on collision. Freeze every initial state/RGB/XML before any policy inference. No TEST panel is opened. These starts may subsequently supply FIT targets only after the causal gate; they never become independent final confirmation.

128 episodes maximum: baseline, exact unchanged replay, placement oracle, release-only control for each of 16 starts × 2 models. Maximum 400 actions/episode, 51,200 actions total, 180 seconds/episode, 6 hours total, zero retries, zero API calls, $0 paid. Stop globally on replay mismatch, timeout or error; retain partial evidence. No rerun or parameter sweep.

Trigger: first time with 20 preceding consecutive grasp-proxy samples, no on-peg sample, latest nut-root rise ≥4 cm, nut–peg XY ≤3 cm throughout, and absolute first-to-last XY-distance change ≤5 mm. This uses only past/current privileged simulator state. It can also trigger on eventually successful policy trajectories; these are preservation controls, never excluded afterward. It is not a causal diagnosis or RGB deployment detector.

Oracle: for at most 60 executed actions, align the held nut to the nearest square-symmetric level orientation and peg-relative height 6.5 cm using the existing pose-action mapping. Descend/align while closed; release only when XY/orientation conditions pass, then hold-open 12 actions and retreat 12 cm. Release-only control skips pose alignment and immediately opens/retreats. No regrasp search or retry. Resume ordinary policy after 60 actions if unfinished; horizon unchanged. These choices borrow collection-controller geometry, not validated correction performance for this setting.

Full unchanged replay is mandatory before either intervention, and pre-intervention policy/simulator traces must match. No-trigger branches must match their entire baseline. All starts count; no favorable success/failure quotas.

## Predeclared progression rule

For a source checkpoint to supply targets, full oracle must repair at least two distinct physical starts, have zero native-success regressions, and repair at least one start not repaired by release-only. This is our conservative engineering progression rule, not a paper-derived threshold or statistical significance test. Report exact counts and every outcome regardless. Controls are never promoted into the primary method after inspection. A failed gate closes real compilation for this condition.

## Observability diagnostic

Baseline replans save current image-encoder features and the final-Euler action-head input, before executed actions. The label is the online stall trigger condition, not future success. Compare image, action-head and action-clock-only predictors on near-peg samples. Use per-start weights, training-only standardization, fixed ridge=1, and no threshold tuning. Fit on starts0–7 and report starts8–15 separately. Require each label to occur in at least two distinct physical starts in each split; otherwise report insufficient coverage, not a fabricated probe score. Probe accuracy measures encoded information; it is not causal evidence or qualified corrective targets. If the causal oracle fails, report observability as a trigger diagnostic only.

## Conditional compilation

Proceed only for a source passing the causal gate and with sufficient FIT/probe coverage. Collect action-slot-aligned eligible FIT targets before fitting; never use old discovery corrections. Compare source, bias, ridge and LP with fixed budgets and independent starts locked before evaluation. The oracle affects more than XY and includes release/rotation, so the previous restricted XY materializer cannot be claimed to compile it unchanged. A correctly scoped target/support contract is required before any real fit. No claim that a privileged teacher is itself a repaired LeWAM checkpoint.
