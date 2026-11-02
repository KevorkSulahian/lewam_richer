# Saved teacher information and correction-content audit

Completed using saved FIT artifacts only. No training, model inference, simulator actions, new collection, development/audit-label scoring or paid compute. This extends the completed113-trace signal audit rather than repeating it. **Share with caveats:** the recorded input/target ambiguity is verified; its cause and effect on policy success are unresolved.

![Teacher phase coverage and exact-history groups](teacher_observability_results/overview.png)

## Two distinct populations

| Population | Evidence | Boundary |
|---|---|---|
| Actual correction-training corpus | Earlier hash-verified113traces,68episodes,7791starts;1038actions strictly after first success (13.32%);38exact current-image duplicate excess frames | No teacher-memory or same-observation student-proposal fields. The sparse490-row physical-stage census and previous feature-neighbor check are already complete. |
| Later paired collection, audited here | 64FIT episodes,5208teacher/student pairs in45episodes; every pair has teacher memory before/after action | Operational collection gate failed; these pairs were never used in the policy fits. Shared source/FIT episodes and collection heuristics limit generality. |

The old training corpus includes post-success maintenance/retreat. The paired collector stops on success: among its5208teacher actions, zero begin after native success and four end in first success. This difference is a collection rule, not evidence that trimming the old corpus would help. Do not combine the denominators or silently remove post-success actions.

## Coverage and actual teacher memory

| Phase before teacher action | Paired rows |
|---|---:|
| pregrasp |1744|
| approach |1660|
| open_raise |1098|
| carry |512|
| secure_lift |157|
| lower |37|

4396/5208rows are ungrasped,220grasped below the4cm lift threshold,592grasped and raised. These are grasp/lift bins, not the earlier four-way task-stage labels. The distribution is heavily shaped by takeover and handback rules; absence of release/retreat before-action phases is not evidence that those behaviors are unnecessary. There are124within-action phase transitions, so the analysis uses **memory before action**, never after-action phase as an input.

The saved memory includes phase, timers, reference index, grasp streak, missing-grasp count, retry count and stored targets. Such information is not an explicit input to the native goal-free two-image policy. Some may be inferable from longer observable history; this audit does not measure that inference.

## Exact learner-history collisions

The deployed collection policy uses one view, history length2, stride1 and the202×202 center crop. During teacher ownership it requests a fresh proposal each step. We hash both cropped frames and independently verify their full raw arrays with exact equality. Normalization is deterministic; all selected timesteps have full history and no goal input.

- **81groups /390rows** have identical two-frame cropped histories; all are within-episode, not across different episodes.
- **30groups** contain teacher commands with maximum raw-coordinate difference greater than1e-6. The first-pass standardized-coordinate threshold counted31groups; this is a units/tolerance distinction, not a disagreement about the raw records.
- **16groups /260rows across15episodes** have maximum pairwise checkpoint-standardized action MSE at least0.01. This threshold describes scale; it was not an experiment gate. Group rows include repeated labels and are not260independent conflicts.
- In all16larger-difference groups, **teacher phase and other memory changed, and simulator-state hashes also changed**. Memory and unseen physical state are therefore confounded.

This establishes that the saved two-frame image history does not uniquely specify the exact teacher command in some collected cases. It does not show contradictory optimal actions, prove that a stochastic policy cannot succeed, or establish the cause of the previous negative learning results. These pairs were never the policy-training corpus. Larger differences may include legitimate multimodal actions, subpixel/unseen state, timed controller transitions or stored-reference choices.

## Descriptive near-neighbor check

To avoid letting long trajectories dominate sample selection, choose at most16evenly spaced teacher records per intervened episode, independent of action values or outcomes:658rows total. Use a fixed10×10RGB spatial average for each of two frames (200×200inner crop), a deliberately coarse pixel proxy; match a different episode with the same grasp/lift bin. No learned encoder/readout or selected distance threshold is used.

| Neighbor phase before action | Rows | Median pixel MSE | Median standardized action MSE |
|---|---:|---:|---:|
| Same phase |363|0.001274|0.3832|
| Different phase |295|0.001351|1.9599|

These are correlated descriptive rows, not independent samples. The groups are not matched interventions; visual distances and hidden states differ, and a coarse pixel proxy is lossy. The contrast motivates separating teacher state from memory; it does not estimate the causal benefit of adding phase. Median teacher/student command disagreement over all5208pairs is0.9921 in standardized MSE, but the unexecuted student command is **not** an observed failure or a validated negative preference label.

## Evidence checks and decision

All64episodes belong to the existing FIT partition; development and audit are excluded. All192paired-row/history/trace files match the prior collection audit's SHA-256 manifest. For every pair, action application and raw image/state/post-state hashes match the trace. Exact-history collisions were verified independently against pixel arrays. All groups and neighbor identities remain inspectable; no outcome was removed.

**Next selected diagnostic:** a matched offline information-gap comparison that separates learner-observable history, privileged physical state, and pre-action teacher memory. This is an oracle diagnostic, not policy training or a reopening of the failed paired variant. See [the fixed next-step design](next_steps/14_TEACHER_INFORMATION_GAP.md). Larger architectures, new encoders and new collection are not justified solely by this audit.

[Main metrics and hashes](teacher_observability_results/summary.json) · [Exact-history audit](teacher_observability_results/exact_history_collisions.json) · [Neighbor identities](teacher_observability_results/neighbor_pairs.json) · [Prior training-corpus audit](SAVED_CORRECTION_SIGNAL_AUDIT.md).

Reproduction scripts: `scripts/rich/audit_teacher_observability.py`, `audit_exact_history_collisions.py`, and `plot_teacher_observability.py`. These use single-use outputs; do not overwrite completed evidence. Bulky row-level records remain in workspace `artifacts/research_v2/teacher_observability_audit_v1/`.
