# Failure-enriched FIT oracle study — frozen before new outcomes

2026-11-12 user “do it” authorizes the proposed bounded collection of repeated placement failures and matched successful controls, followed by the unchanged oracle. This is a new local scope; earlier studies are closed. Zero API/subscription/paid compute. No LLM editor or real weight fitting is launched by this contract.

## Population and budgets

64 fresh shared factory starts, two unchanged checkpoints (original `9a4b1e29…`, retrained rich `8c489405…`), one fixed flow draw per start/source. All initial states/RGB/XML are frozen before inference. Exclude known saved starts and all demonstration initial-state hashes; collisions stop without replacement. Every start is prospectively FIT: indices0–31 diagnostic fit,32–63 diagnostic assessment. No final TEST panel is opened. Original pretraining exposure is not guaranteed absent; this is not a causal test of supervision methods.

First finish all 128 baseline episodes. Then select at most32 source/start cases, with up to3 further episodes each: exact replay, unchanged placement oracle, unchanged release-only control. Maximum224episodes/89600actions/8hours;180s/episode and400actions/episode. No retries, added starts, replacement cases or horizon extension. Stop globally on any mismatch, error or timeout; retain partial evidence.

## Selection before interventions

Within each checkpoint and each fixed half, eligible failures have baseline native failure and a non-null unchanged stall trigger. Select the first up to4 by physical-start index; retain all remaining failures in the screened inventory. Match each selected failure greedily, in ascending failure order, to one triggered native success without replacement in that same source/half. Minimize the predeclared squared distance:

`(difference in trigger nut–peg XY / 0.01 m)^2 + (difference in trigger nut-root rise / 0.02 m)^2 + (difference in trigger action / 100)^2`.

Ties use ascending start index. Geometry is the last post-action sample before trigger. If no control exists, retain the unmatched failure with an explicit missing-control record. No oracle outcome, future intervention trace, or favorable controller result participates in selection. Freeze selected IDs, matching scores and baseline-file hashes before any intervention.

Report all128 baseline outcomes separately from the selected comparisons. Selected success rates are conditioned on baseline outcome and must not be presented as unselected generalization. All retained selected cases count, even unsuccessful oracle attempts.

## Unchanged intervention and verification

Reuse the prior `placement_oracle.py` and `oracle_screen.episode` byte-for-byte. The 20-sample past-only stall trigger, 60-action pose alignment/descent/release/retreat oracle, release-only control and 400-action horizon are unchanged. Read the preceding oracle PLAN for detailed thresholds. No controller tuning or selection among arms after results. Original and rich use the same policy/checkpoint/normalization/flow settings as before.

Full exact replay must pass before interventions. Verify every pre-intervention state/pixel/action/policy prefix, identical trigger time, unchanged source weights and durable hashes. The privileged teacher is not a deployable RGB policy or weight repair.

## Interpretation and downstream gates

Keep the prior causal progression rule per checkpoint: at least2 distinct repaired physical starts,0 native-success regressions, and at least1 repair not achieved by release-only. Additionally report whether at least2 triggered successful controls were tested; missing preservation coverage prevents claiming readiness. These are our engineering criteria, not thresholds from the paper or significance tests. Do not pool models or correlated flow samples to satisfy distinct-start counts.

Report fit/assessment halves separately. A source may have a promising causal effect without enough examples for benefit prediction. Repair-benefit labels require the paired native outcomes; predicting the geometric trigger is not an adequate substitute. Any benefit probe must use pre-action features, train-only scaling, the fixed physical-start halves, clock controls, and sufficient positive and negative physical starts in both halves. Insufficient coverage is unmeasured, not a failed learned representation.

Only replicated causal benefit with preservation and adequate target/observability coverage can justify a separately source-pinned compilation contract. The current XY-only materializer cannot silently compile this seven-coordinate privileged controller. No automatic training, extra API calls, new confirmation pool or expansion of this scope.
