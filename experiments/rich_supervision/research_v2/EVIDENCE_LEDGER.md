# Evidence ledger: tested, restricted and unmeasured

2026-10-28: [local component gradients](COMPONENT_GRADIENT_REPORT.md) measured on
12 fixed fit episodes. Corrective/ordinary action norm ratios are 7.6–10.8x, with
weakly positive median cosines. This new scope does not reopen the old incomplete
mechanism audit or establish causal interference. Current-state geometry/stage
evidence is now separately corrected and measured; see
[corrected labels](CORRECTED_LABEL_EVIDENCE_REPORT.md). All policy-efficacy claims
remain unmeasured for these new candidates.

Latest v2 correction: [the transition/source audit](ACTION_TRANSITION_REPORT.md)
qualifies the pooled action gains (277/444 development rows precede takeover).
Actual corrective gains over matched ridge/persistence remain uncertain. It also
identifies v1 geometry/stage labels at t−1 with a reversed geometry baseline;
current-state and causal-persistence interpretations are withdrawn pending a
versioned correction. Action targets and the frozen Step 1 study are unaffected.

This ledger describes scientific evidence before v2. New software does not change
an unmeasured question into a negative finding. Older A/B/C/D identifiers refer to
different studies; do not combine their scores.

| Question | Prior evidence | Status / useful next comparison |
|---|---|---|
| Do progress corrections plus preservation improve the original Square policy? | RSS: frozen 82%, ordinary 80%, D 75%; D−frozen −7 points, interval −15.7 to +1.3. | Completed negative comparison under its recipe; Step 1 preserved. |
| Is the extra correction coverage useful? | 131 jointly successful cases used; 59 progress-only successes excluded. | Unmeasured learning benefit; compare 131 vs 190 at equal update exposure. |
| Can the native policy optimize actions? | Basic eight-example memorization check reduced action loss 99.58%. | Technical learnability only; no generalization claim. |
| Can corrective actions be read from the current representation? | New 2,280-row corrective cache: best visual ridge MSE 0.4269 at transformer 0; privileged nonlinear 0.3119; mean 1.0199, previous-action persistence 0.1486. | Partial readout information, but all learned readouts trail persistence; no policy utility or unlearnability claim. |
| Does physical-state input help? | Tiny state smoke fit examples but worsened adaptation holdout. Four-condition 80-fit/20-holdout study gave very similar action-flow losses. | Restricted negative evidence, one seed/familiar pretraining data; not full state-policy or sensor-fusion evidence. |
| Does more trainable capacity help? | Last transformer-block unfreezing improved fitting loss, not held-out loss in the small offline recipe. | Restricted; encoder/earlier layers and architecture size stayed fixed. |
| Does full-network corrective continuation help? | RSS continued all native parameters with frozen BN running statistics. | Already tested for that encoder/recipe; merely unfreezing everything is not a new experiment. |
| Does from-scratch geometry supervision help? | Square vanilla TEST 43/50 and 39/50; relative-location arm 36/50 and 36/50 at two noise seeds, one training seed. | Completed negative comparison, not a broad proof that geometric information is useless. |
| Can grounding labels be learned? | Corrected head LR improved held-out box IoU; downstream action/task gains were not established. | Predicting labels and using them for control are separate questions. |
| Do pretrained encoders, less spatial compression or spatial tokens help? | No completed matched policy study in this program. | Unmeasured; native options exist but availability is not evaluation. |
| Is useful information lost in the embedding/world predictions? | New 3,720-row probes: visual geometry ridge best 0.1644 versus mean 1.0161/persistence 0.0044; visual stage nonlinear best 0.9388 accuracy/0.9138 macro-F1. Spatial averaging is worse than maps/grids. | Measured readout differences, not policy utility or causation; future-state and component-gradient diagnostics remain pending. |
| Are ordinary and corrective objectives in harmful conflict? | Intended gradient diagnostic incomplete. | Unmeasured; cosine alone would still not prove harmful task interference. |
| Are semantic teacher labels trustworthy/useful? | 96-image technical inference/cache smoke; quality gate, full cache and student study incomplete. | Unmeasured efficacy; validate labels before costly generation or distillation. |
| Do wider/deeper LeWAM or stronger fusion help? | No completed matched scaling/fusion study. | Unmeasured; ordinary/rich pairs within each capacity/input setting. |
| Does longer temporal context, depth or another camera help? | Current studies primarily use two-frame scene images. | Unmeasured; native observation/temporal alignment and availability first. |
| Does a promising method generalize to Tool Hang? | Earlier Tool Hang pilots did not show a consistent gain; original semantic/final study deferred. | New method needs independent matched replication; prior failed teacher gates remain relevant. |

Primary records: [research closeout](../RESEARCH_CLOSEOUT.md),
[implementation audit](../IMPLEMENTATION_STATUS.md),
[state flexibility](../STATE_FLEXIBILITY_RECOVERY_REPORT.md),
[mechanism failure ledger](../RSS_MECHANISM_REPORT.md),
[Square from scratch](../SQUARE_REPORT.md),
[grounding diagnostics](../GROUNDING_DIAGNOSTIC_REPORT.md), and
[teacher feasibility](../TEACHER_FEASIBILITY_REPORT.md).

All new variants currently have `experiment_status: not_run`. No completed fit or
scored trial is reclassified as pending work. Historical confirmation is retained
as evidence and cannot select v2 models.

2026-10-27 v2 engineering update: the [local native preflight](LOCAL_PREFLIGHT_REPORT.md)
passed on four real TRAIN windows and one recorded simulator action. Layer capture,
source prediction parity, finite nonzero gradients and unchanged weights now have
local CUDA evidence. None of the unmeasured efficacy/readout/conflict questions in
the table is answered by this miniature check. No paid job was launched.

2026-10-27 measured readout update: the [local information probes](INFORMATION_PROBES_REPORT.md)
completed the full 3,720-window cache and all three target families. They answer
the restricted readout questions above, not the policy-efficacy questions. No paid
job, policy update, extraction simulator action or scored rollout was launched.
