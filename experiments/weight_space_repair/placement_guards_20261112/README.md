> Native follow-up is now complete: [comparison report](../placement_guard_run_20261112/REPORT.md). The implementation/saved-scan milestone below is historical; its setup file remains disabled.

# Placement guard implementation and saved-data check

Implemented a separate experimental trigger, guarded teacher and native episode adapter. The archived `placement_oracle.py` and `oracle_screen.py` are unchanged. This milestone establishes tested control-flow behavior and retrospective eligibility, **not safe native repair**. No native episode, model inference, weight edit, API/subscription call or paid compute was launched.

## Changes

- Trigger: retain the old proximity/grasp conditions, additionally require a20-sample window whose vertical range and horizontal-distance range are each at most5mm, with at least60actions remaining. Range checks reject movement that returns to the same endpoint. All inputs precede the action being considered.
- Teacher: relinquish control on observed grasp loss during alignment, after28 alignment commands without a phase transition, or at60 total teacher commands. A stopped instance never rearms; fallback is the current clipped policy action, not a cached command or an assumed neutral action. Grasp loss during release is expected and does not itself abort.
- Instrumentation: record pre-action pose/horizontal/angular errors, individual release conditions, phase and grasp, issued commands, observed end-effector translation since the preceding call, next phase and stop reason. Command units and observed translation in metres differ; this log is not a direct actuator tracking-error measure.
- Separate adapter: `weight_space_repair/placement_guard_screen.py` supports baseline/replay, instrumented legacy, trigger-only, teacher-only, combined and release-only arms. It retains trace/features/teacher records, time limits and exact pre-intervention checks. The adapter has not yet been qualified in a native simulator run.

Defaults are exploratory engineering choices;5mm is a starting tolerance, not a learned threshold or a paper requirement. The initial setup was frozen before scanning saved eligibility. No threshold search or retuning followed. A subsequent input-validation fix rejects nonfinite fallback commands before clipping; `SETUP_v1.json` and `saved_scan_v1.json` preserve the initial hashes/results. V2 defaults and eligibility outcomes are identical.

## What the saved baseline scan shows

All127 scored baseline stage files were hash-verified; original034 remains unknown. The scan reproduced every original first-trigger time before evaluating the new rule. It evaluates only the trajectories of unchanged policies, up to their recorded success/end. After any actual intervention, the subsequent trajectory would change; this scan cannot establish its outcome.

| Source | Successful baselines triggering: old → new | Failed baselines triggering: old → new |
|---|---:|---:|
| Original | 24 → 5 | 2 → 2 |
| Rich | 16 → 3 | 1 → 0 |

| Previously audited case | Old first trigger | New first trigger |
|---|---:|---:|
| Original051 (previous rescue) | 200 | 235 |
| Original055 (previous regression) | 116 | 136 |
| Original059 (persistent failure) | 121 | 165 |
| Original063 (previous regression) | 112 | 116 |
| Rich007 (late failure) | 398 | None |
| Rich030 (preserved success) | 210 | None |

The new rule interrupts fewer baseline successes, but **still reaches both previously harmed original cases**, now at different times. It does not discover additional failure cases in this cohort. Rich loses its only failed eligible case; the new rule requires a full60-action opportunity. Lower trigger counts must not be presented as fewer regressions, higher task success, or better rich-model repair. The cohort informed the design motivation and is exposed development evidence, not independent validation.

## Comparison setup for native qualification

| Arm | Trigger | Teacher | Purpose |
|---|---|---|---|
| Baseline / replay | No intervention | Ordinary policy | Outcome reference and exact replay |
| Legacy | Old | Instrumented old | Check instrumentation and old behavior |
| Trigger-only | New | Instrumented old | Isolate trigger package, including remaining-budget gate |
| Teacher-only | Old | Guarded | Isolate teacher stop behavior |
| Combined | New | Guarded | Test interaction |
| Release-only | Old | Historical release control | Retain control for opening/retreat |

This is a development comparison, not paper-ready confirmatory evaluation. The trigger package changes both motion eligibility and available intervention opportunity; late cases must be reported separately. Release-only at the old trigger is a reference control, not a timing-matched control for a delayed new trigger. A confirmatory mechanism claim needs a release control at that same new trigger as well; do not infer specificity from the current arm menu alone.

Before a native launch, freeze a new concrete contract with case IDs/seeds, checkpoint/source hashes, immutable output, episode/action/wall-time limits and a$0 paid/API cap. Require exact unchanged-command/prefix checks, one takeover per episode, all outcomes and abort reasons, and explicit source/split/late-opportunity accounting. Never relaunch completed or ambiguous historical episodes. New starts must be excluded from existing starts and remain separate from final evaluation; familiar-case engineering checks, if included in a new contract, must be labelled exposed. The saved original034 case is not a pending retry.

`SETUP.json` deliberately has `execution_enabled: false`; it is implementation metadata, not a launch authorization or executable run contract. No launcher is installed. The current user request was used to implement and test the proposed changes; a native run's concrete scope is not silently inferred from older consumed contracts. Paid compute remains on hold under project rules.

Qualification still requires measured preservation and repeated benefit, followed by adequate paired-benefit coverage and a realizable weight-edit target. Neither aborting to policy nor fewer triggers proves safety. No checkpoint is promoted and no fitting is queued.

## Validation

The scoped implementation suite passed164 tests before the final nonfinite-input hardening. After that change, all6 affected guard/adapter tests passed. Tests cover descent, oscillation with equal endpoints, insufficient history/opportunity, nonfinite inputs, permanent grasp-loss fallback, alignment/total budgets, legitimate release, synthetic instrumentation-only command equivalence and rejecting unknown arms without creating output. They establish software semantics, not robot/task success. The full-suite warning is the existing optional `ale-py` dependency warning.

Reproduce the saved-only scan from the checkout:

```bash
PYTHONPATH=.:experiments/weight_space_repair ../artifacts/research_v2/native_runtime/bin/python experiments/weight_space_repair/placement_guards_20261112/scan_saved.py
```

See [saved scan](saved_scan.json), [setup and hashes](SETUP.json), and [validation receipt](validation.json). The preceding [trace audit](../enriched_oracle_20261112/trace_audit/REPORT.md) remains the motivation, with all negative results intact.
