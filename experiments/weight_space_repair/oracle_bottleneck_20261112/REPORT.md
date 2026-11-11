# Oracle correction and observability: completed bounded study

2026-11-12. The saved-data separation and the new 128-episode local screen are complete. We found **one original-model placement repair that release-only did not achieve**, with no original-model regressions. It is a useful lead, not a qualified repair method: replication on a second distinct start was required before real weight fitting. Rich did not improve and had a regression. No real weight edit, fitting bank or independent final evaluation was produced.

## 1. Saved-data failure separation

Verified 152 saved trajectories from only 16 physical starts: 32 source discovery trajectories plus 120 prior transport interventions. They are correlated trajectories, not 152 independent examples. Original source failures split into 3 transport-grasp-loss, 2 held-near-peg unfinished, and 1 no-raised-grasp case. Rich source failures split into 3, 1 and 1 respectively. These descriptive categories motivated a placement-specific oracle; they are not identified causes. Full classification rules, exclusions and input hashes are in `separation.json`.

## 2. New FIT oracle experiment

All 16 fresh factory starts were fixed before inference and assigned prospectively to FIT. Known saved start hashes and demonstration initial-state hashes were excluded; no replacement or success/failure quota was used. Both original (`9a4b1e29…`) and retrained-rich (`8c489405…`) use the same starts and fixed flow seeds. Start IDs below belong to this new run, not earlier discovery runs.

| Checkpoint | Baseline / 16 | Placement oracle / 16 | Repairs | Regressions | Release-only / 16 |
|---|---:|---:|---|---|---:|
| Original | 14 | 15 | 011 | none | 13 |
| Retrained rich | 14 | 13 | none | 003 | 11 |

![Every new FIT outcome](outcomes.png)

The trigger uses 20 prior grasp samples near the peg with little XY-distance progress; it does not use future success. It fired on six original trajectories, only one of which eventually failed under baseline, and four rich trajectories, all of which eventually succeeded under baseline. Thus this trigger is not a reliable definition of “needs correction.” Its false interventions matter.

On original start 011, baseline and release-only both fail at 400 actions. The placement oracle triggers at action 135 and succeeds at action 176 after 41 teacher actions. Its pose alignment/descent component supplies value beyond simply opening the gripper in this example. This does not isolate which pose component is responsible or establish a general circuit.

On rich start 003, baseline succeeds at action 202, but both oracle and release-only fail within the unchanged 400-action horizon. The oracle had 60 teacher actions and then resumed ordinary policy. Rich's two baseline failures, starts 014/015, never triggered. We therefore cannot infer that the oracle could not repair rich failures; those failures were outside its observed coverage. We can infer that it harmed one successful rich trajectory.

The original progression gate failed because only one distinct failure was repaired (two required). Rich failed because it had no repairs and one regression. These are our predeclared conservative engineering rules in `PLAN.md`, not thresholds from the reference paper. No threshold, controller, horizon, split or case set was changed after outcomes.

## 3. What the features reveal—and what remains unmeasured

Baseline image-encoder and final-Euler action-head features were captured before actions. Probe fitting uses starts 000–007 and assessment uses 008–015, all within FIT. Only near-peg samples enter; each physical start has equal total weight. Training-only normalization, ridge=1 and threshold=0.5 were fixed; there was no tuning on assessment scores.

| Original features | Assessment AUC | Balanced accuracy | Sensitivity |
|---|---:|---:|---:|
| Image encoder | 0.733 | 0.472 | 0.050 |
| Action-head input | 0.718 | 0.464 | 0.149 |
| Action clock only | 0.728 | 0.500 | 0.000 |

![Probe metrics with clock baseline](probe.png)

There are 124 assessment samples but only seven physical starts, and only two starts contain positive labels. AUC here measures ranking, not a functioning detector at the fixed threshold. The similar clock-only AUC prevents attributing the ranking result specifically to informative visual or action representations. This limited linear diagnostic does not prove that the representations lack useful information.

Rich has only one positive assessment start, below the predeclared two-start coverage requirement, so no probe score is reported. This is insufficient coverage, not a measured observability failure.

**The probe label is the privileged stall trigger, not whether intervention improves native success.** With only one repaired physical start, repair-benefit observability remains unmeasured. We must not substitute trigger prediction for recognizing when a correction is needed.

## 4. Compilation disposition

Real LP/ridge/bias fitting was not run: neither source passed the causal prerequisite, and there is no replicated, qualified FIT target bank. The original single repaired case is retained as a research lead, not promoted into a training target by itself. Existing compiled-target tools remain synthetic-tested. This oracle changes pose and gripper commands, so the older XY-only materializer is not an implementation of this teacher.

## What this resolves and the next useful step

We have narrowed the question from a global speed adjustment to a specific placement correction, demonstrated one controlled repair, and shown why the current trigger is too broad. Data coverage—not just optimization—is now an explicit limitation. We also measured a weak trigger diagnostic that does not outperform timing in a convincing way; the actual benefit detector is still unmeasured.

A proposed next study would first collect a bounded new FIT baseline pool, retain every outcome, and identify repeated placement failures plus matched successful near-peg cases. Freeze that selection and an assessment split before applying the **unchanged** oracle and release-only control. Report the screened population and selected population separately; final generalization must still use unselected independent starts. If replicated corrections and preservation hold, use counterfactual benefit labels to study selective observability, then compile. This is a new proposed scope, not a queued run or a relaxation of this closed study.

## Validation, resources and evidence

128 episodes, 25,737 executed actions, 2,684.02 seconds (44.73 minutes). Zero API calls, zero subscription calls, $0 paid compute; no retries. Verified all 640 trace/feature/raw-command/stage/teacher artifact hashes plus contract source/input hashes. Independently checked 76 full replays (32 baseline repeats plus 44 no-trigger branches), 20 intervention prefixes and all 32 baseline feature replays. All 16 initial states were unique. Unchanged policy weights were verified by the native runner.

`results.json` includes every outcome, progression rule, class coverage and probe prediction. `LOCAL_CONTRACT.json`, `PLAN.md`, archived sources and `split_lock.json` bind the run. Native evidence is outside Git at `artifacts/research_v2/oracle_bottleneck_20261112_v1/`; source archive and log are in the sibling `_preparation/` directory. Original source-pretraining exposure is not guaranteed absent; this is not a controlled causal comparison of training methods.

Tests and artifact hashes are recorded in `validation.json`. The native scope is closed; no automatic extra cases, retries, fitting, paid calls or independent evaluation are queued.
