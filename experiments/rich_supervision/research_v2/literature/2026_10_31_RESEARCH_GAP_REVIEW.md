# Research gap review — 31 October 2026

**Yes: substantial hypotheses remain untested. The strongest gaps concern what corrections mean, whether the learner can observe the information needed to imitate them, and which spatial information reaches the policy. Another scalar weight or a larger transformer alone would not resolve those questions.**

This is a targeted review of primary papers and author sources available by 31 October 2026, checked against repository code and completed reports. It is not an exhaustive systematic review or a replication of external results. Several October papers are new preprints. Their reported gains are evidence in their own settings, not predicted gains for Square or LeWAM. No fitting, feature extraction, inference, simulator action, collection, audit rescoring or paid job ran for this review. One existing fit-only trace's schema was inspected.

## 1. What our evidence actually establishes

The [history pilot](../HISTORY_PILOT_RESULTS_REPORT.md) found no gain from its executed-command adapter under the fixed ten-pass continuation recipe. Its ordinary controls also fell below the frozen reference. The [buffer diagnostic](../PROJECTOR_BUFFER_RECOVERY_REPORT.md) found that replacing adapted projector running statistics with source statistics did not rescue any tested arm. That is not an intervention on normalization throughout training.

Do not erase earlier controls: the [completed RSS study](../../RSS_RESULTS_SUMMARY.md) already included frozen-policy output preservation, a balanced-loss arm, and code that freezes running statistics during training. Preservation reduced degradation descriptively but did not demonstrate improvement over the frozen source. Those tests constrain a simple “add preservation/freeze normalization” explanation; they do not test every representation-alignment or retention method.

The current evidence supports a negative result for specific corrective-adaptation recipes. It does not establish that richer information is generally useless, that LeWAM has insufficient capacity, or that all representations have been tested. Existing probes, source-pretraining exposure, and reused development starts also limit causal/generalization claims.

## 2. Missing distinctions that change the next experiment

### A. A correction is not just another successful action target

**Research:** [Set-Supervised Diffusion Policy, 1 June 2026, v1](https://arxiv.org/html/2606.01865v1) uses paired robot-proposed and teacher-corrected chunks to construct acceptable action sets. Its online algorithm queries the robot during teacher control, retaining both proposals at the same observation. Its offline demonstration variant can instead construct synthetic negatives; those are not observed failures.

**Our implementation:** the pilot consumes ordinary and corrective targets through the native objective. The inspected fit trace contains `states`, `post_states`, `actions`, `pixels`, and `success`, but no separate rejected proposal. The collection prefix and teacher suffix occupy different states; adjacent actions cannot automatically form a same-observation preference pair. A frozen-policy proposal reconstructed later would be a counterfactual proposal, not proof of an actual failure.

**Gap:** we have not tested a correction-aware objective with valid paired supervision. First determine which pairs actually exist and which would require a new inference/collection contract. SDP is a diffusion method; transferring it to LeWAM flow matching requires an explicit objective derivation and tests, not copying a loss name.

### B. Successful teachers may use information unavailable to the student

**Research:** [Student-Informed Teacher Training, February 2025 revision / ICLR 2025](https://arxiv.org/html/2412.09149v2) explicitly addresses privileged teachers whose behavior cannot readily be inferred from a student's limited observations. It jointly shapes teaching behavior toward what the student can imitate.

**Our implementation:** the corrective controller uses simulator geometry, grasp state and internal phase. The pilot receives images, optionally executed-command history. Stage and geometry probes measured readability, but did not establish that the student can distinguish every action-relevant controller state. Strong stage classification is not proof of precise control information.

**Gap:** stage-matched conditional action ambiguity and teacher/student observability remain unresolved. Inspect visually similar fit observations with different corrective commands and distinguish plausible multiple solutions from conflicting labels. Privileged state may be used to diagnose this, but deploying it as a policy input changes the task and must be a separate declared condition. Do not blame partial observability solely because a probe is weak.

### C. We have not tested the spatial representation changes we originally proposed

**Research:** [Patch Policy, 20 July 2026](https://arxiv.org/html/2607.18236v1) feeds frozen dense visual patch tokens to a policy with a causal attention layout. [CoRP, 6 October 2026, preprint](https://arxiv.org/html/2610.08183v1) instead finds a task-adapted encoder and learned token compression effective in its setting: its frozen-encoder ablation scores 77.2% versus 97.0% on LIBERO. Its task classification can remain strong while control fails. [More Structure, Not More Capacity, 10 July 2026, preprint](https://arxiv.org/abs/2607.09825) supplies a narrower object-slot comparison on ManiSkill tasks, with its main controlled result on PickCube.

**Our implementation:** the current DINOv3 wrapper freezes the backbone and returns a single feature vector through `self.vit(pixels)`. It does not expose a patch grid or learned spatial resampler. The native ResNet has keypoints, and we probed their information, but have not run the roadmap's matched spatial-token encoder comparisons.

**Gap:** pretrained spatial tokens, learned spatial compression, and limited encoder adaptation need separate controlled tests. The papers do not agree on a universal rule to freeze, fine-tune, compress, or preserve all tokens: task and architecture matter. CoRP's variational bottleneck is not LeWAM's SIGReg; its ablation is not a reason to remove SIGReg. A new encoder also changes the source representation distribution, so replacing it inside an existing policy without alignment/retraining is not a fair ready-made comparison.

### D. Retention is broader than swapping normalization buffers

**Research:** [RETAIN, ICLR 2026 / February 2026 v3](https://arxiv.org/html/2512.08333v3) combines pretrained and adapted model parameters to preserve generalist robustness. [RARA, 17 October 2026 v2, preprint](https://arxiv.org/html/2610.13578v2) retrieves relevant source demonstrations, aligns target representations using action-related matches, then constrains source-representation drift during adaptation. Its random-source and random-pair ablations warn that arbitrary anchoring can be harmful.

**Our implementation:** source-to-final weights changed as well as buffers. The recent pilot did not include RARA-style retrieval/alignment or parameter merging. Earlier RSS output preservation is related but not equivalent. The ordinary continuation deficit is an unresolved obstacle even before adding corrections.

**Gap:** distinguish loss of source behavior from new correction learning using matched ordinary controls. RETAIN's VLA modality-specific recipe does not map directly onto LeWAM's joint transformer; the old buffer-only experiment is not a model-merging test. Any merged-model diagnostic would need a declared buffer policy and endpoint, not a development sweep. A normalization mismatch could otherwise confound it again.

### E. Correction timing, coverage and weighting are different questions

**Research:** [AutoIntervene, 7 August 2026, preprint](https://arxiv.org/html/2608.07065v1) collects interventions using visual/action support, distinguishes takeover from handback, and iterates after policy updates. [DiscoDemo, 23 October 2026, preprint](https://arxiv.org/html/2610.32093v1) studies diversity among successful solutions and finds it complementary to corrective collection. Its main generated-data setting uses 3,000 demonstrations and a pretrained pi0.5 learner—far larger and different than our correction corpus.

**Our implementation:** the collector uses fixed takeover steps 80 and 120 on unfinished frozen-policy rollouts. “Unfinished” does not label the next robot action as wrong. The cached corrections describe the frozen policy's visited states, not necessarily the failure distribution of a subsequently adapted policy. The newest pilot includes all 113 fit traces, but repeated overlapping windows do not equal 113 independent solution modes or 7,791 independent situations.

**Gap:** measure onset/stage coverage, redundancy, tail length and whether command changes align with genuine recoveries before changing a global weight. Inspect whether success-preserving diversity and targeted recovery cover different needs. Iterative collection would require new work; the present review does not authorize it. Changing collection policy changes the scientific question and should not be bundled with architecture changes.

### F. Sample utility can differ within the correction set

**Research:** [Quality over Quantity, March 2026, preprint](https://arxiv.org/html/2603.09056v1) uses influence-style comparisons with desirable validation behavior to curate demonstrations, with trajectory-level aggregation and a local maximum rather than a global average comparison. [SIRIUS, RSS 2023](https://roboticsproceedings.org/rss19/p005.pdf) is an older relevant precedent for intervention-aware weighting and deployment-data management.

**Our implementation:** the component-gradient diagnostic used six paired batches from 12 fit episodes. Ordinary and corrective windows were not state/stage matched. Its 8–11× norm difference is real for that sample, but does not identify which trajectories help, nor establish 0.1 as an optimal coefficient. The earlier balanced arm also failed to improve.

**Gap:** fixed within-TRAIN diagnostic partitions can support per-stage/trajectory utility checks without accessing sealed audit labels. Such checks remain proxies; they cannot establish task-success improvement. A learned filter must not use the existing confirmation/audit outcomes or hide discarded failures.

## 3. Other relevant directions, with lower immediate priority

- [RECAP / pi-star0.6, official November 2025 report](https://www.pi.website/blog/pistar06) combines demonstrations, corrections and autonomous experience through advantage-conditioned policies. It illustrates a richer learning signal than copying successful corrections, but a value/reward pipeline and online experience are substantial new dependencies. It is not a cheap substitute for the current pilot.
- [PACE, September 2026 v3](https://arxiv.org/abs/2606.00537) treats execution horizon as a phase-dependent decision. Our fixed prefix of two actions is a specific deployment choice; it is not every chunking strategy. Keep execution changes separate from supervision effects.
- [REMAC, January 2026 / ICLR 2026](https://arxiv.org/abs/2601.20130) targets asynchronous execution mismatch. Our local synchronous evaluator does not demonstrate that problem, so it is not the first explanation to pursue.
- The underlying repository identifies [LeWAM: End-to-End World and Action Modeling with JEPAs, 8 October 2026](https://arxiv.org/abs/2610.12818). Similar titles/arXiv entries should not be substituted when interpreting the actual implementation.

## 4. Revised priority: audit the learning signal before another fit

The [weight 0.1 proposal](../next_steps/07_CORRECTIVE_WEIGHT_CONTROL.md) remains a legitimate bounded ablation, but this review does **not** support treating it as the uniquely justified next experiment. Nor does it support a large-model sweep. Recommended order:

1. **Saved-data correction audit:** inventory same-observation paired proposals, takeover rules, stage/action ambiguity, correlated-window counts and successful-solution coverage. Use existing fit data and fixed code only; no new policy inference, rollout or audit scoring. Produce a concrete feasible/unsupported list, not another generic bottleneck label.
2. **Retention and representation decision:** identify one observable mechanism and one appropriate control. If reliable paired correction labels exist, a correction-aware objective becomes possible. If perception lacks needed spatial information, design a small spatial-token comparison. If source retention is the dominant unresolved issue, specify an alignment/retention control that differs materially from prior RSS preservation. Do not combine all three.
3. **One budgeted prospective test:** name the exact data, objective, architecture, trainability, source initialization, exposure, endpoint, deployment inputs and cost. Include ordinary/rich controls and the frozen reference. Failure closes that tested variant; do not keep chasing coefficients on the same development panel.
4. **Fresh confirmation only after a useful screen:** reused development starts cannot provide independent confirmation. Lock new cases and adaptation seeds before a positive claim. Tool Hang and broader tasks remain future replication, not implied evidence.

The original negative paper stays frozen. No new experiment is authorized by this document.

## 5. Repository evidence inspected

- [RSS results](../../RSS_RESULTS_SUMMARY.md), including preservation and balanced arms.
- [RSS training](../../../../lewam/rich_supervision/rss_training.py): output-preservation loss and frozen running-statistics behavior.
- [Collection entrypoint](../../../../scripts/rich/collect_rss_corrections.py): fixed takeover schedule and frozen-policy prefixes.
- [Progress controller](../../../../lewam/rich_supervision/rss_corrections.py): privileged geometry/grasp/phase.
- [Native image encoders](../../../../lewam/models/encoders.py): keypoint ResNet and frozen single-vector DINOv3 wrapper.
- [Pilot batch provider](../../../../lewam/rich_supervision/history_pilot_data.py) and [native objectives](../../../../lewam/rich_supervision/research_models.py).
- [Component gradients](../COMPONENT_GRADIENT_REPORT.md), [corrected labels](../CORRECTED_LABEL_EVIDENCE_REPORT.md), [pilot results](../HISTORY_PILOT_RESULTS_REPORT.md), [buffer recovery](../PROJECTOR_BUFFER_RECOVERY_REPORT.md).

Fit-only schema spot-check: `demo_0_t120_s7007002.npz`, SHA256 `86600f4b2076bc5439b56531de9703271c1a77dfefbc074b20b6f153ba5362b0`, under workspace `artifacts/research_v2/information_cache_inputs_v1/`. Its keys/shapes were inspected without fitting or scoring. This is not a full corpus inventory.

Search coverage included correction/preference learning, intervention timing, data curation, teacher/student observability, adaptation retention, dense/spatial visual representations and action chunk execution. Primary HTML methods/ablations were inspected where available; the object-slot and PACE entries were screened at the abstract level. No claim of exhaustive literature coverage, external reproduction or conference acceptance is made for papers marked preprints.
