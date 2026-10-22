# What the Square losses and evaluations say

**Measured:** both models learned the training demonstrations, while held-out action loss worsened late in training. Location supervision improved position prediction but reduced final task completion. The exact causal mechanism is unresolved.

![Training and validation losses](figures/square_diagnosis_learning.png)

| Complete passes | Vanilla TRAIN action loss | Vanilla validation | Location TRAIN action loss | Location validation |
|---:|---:|---:|---:|---:|
| 1 | 1.994 | 1.900 | 1.994 | 1.900 |
| 10 | 0.706 | 0.837 | 0.702 | 0.778 |
| 20 | 0.592 | 0.744 | 0.591 | 0.749 |
| 30 | 0.533 | 0.753 | 0.533 | 0.743 |
| 60 | 0.423 | 0.841 | 0.422 | 0.860 |
| 90 | 0.358 | 0.981 | 0.357 | 0.984 |
| 120 | 0.341 | 1.032 | 0.340 | 1.037 |

Both TRAIN action losses fall about83% from pass1 to pass120, ending at0.341/0.340. Each model saw every training start120 times (32,280 updates). This is evidence of effective optimization, not a stalled or untrained model. Validation action loss improves early, then rises while training loss keeps falling: an offline overfitting pattern. vanilla: pass28 at 0.716, then 44.1% higher at pass120; location: pass21 at 0.728, then 42.4% higher at pass120. Fifteen-pass averages give the same pattern, rather than relying on a noisy single minimum. This does **not** prove that an earlier checkpoint completes more tasks; earlier checkpoints have no scored rollouts, and the fixed pass120 result stays primary.

The action metric is native flow-matching prediction loss on expert demonstration frames, not percentage of wrong actions, physical distance or a task-completion score. Training uses varying randomness/crops; validation randomness/crops stay fixed across passes. Small differences between the two final action losses do not explain all closed-loop behavior.

| Fixed pass120 validation metric | Vanilla | + location |
|---|---:|---:|
| Action-flow loss | 1.032 | 1.037 |
| Relative-translation coordinate MAE | 0.730 cm | 0.617 cm |

The location arm's translation error is 15.5% lower, but its final action loss is almost unchanged. The geometry head learned its supervision, and32,280 capped auxiliary updates were independently verified. This is not evidence that location information was ignored. It is evidence that this geometry objective did not improve final control in this pair. Geometry is measured on expert-source frames, not on the states encountered when the learned policy makes mistakes. The head is absent from policy inference.

| Partition | Vanilla, noise70007 /170007 | + location, noise70007 /170007 |
|---|---:|---:|
| Validation | 24/30 · 24/30 | 21/30 · 23/30 |
| Test | 43/50 · 39/50 | 36/50 · 36/50 |

Vanilla averages82% versus72% for location across the two TEST noise settings. These reuse the SAME50 starts and one training initialization; they are not100 independent starts or two independent training replicas. Location loses more previously solved cases than it gains at each seed.

| TEST noise | Cases gained by location | Cases lost by location | Lost cases where nut never came within3cm of peg horizontally |
|---|---:|---:|---:|
| 70007 | 3 | 10 | 8/10 |
| 170007 | 3 | 6 | 5/6 |

This offline motion audit reads all200 retained TEST numeric recordings and each episode’s original XML. In the lost cases, much of the deficit occurs before the nut reaches the peg horizontally. It is not limited to final insertion precision. Horizontal proximity is a post-hoc descriptive proxy, not a native grasp or insertion label; exact grasp/contact/rotation failure stages have not been independently annotated. The numeric evidence also retains2/4/6cm height-threshold sensitivity without changing official success labels.

[Inspect first fixed TEST case, demo100](http://127.0.0.1:4188/test/?episode=0&left=0&right=1): vanilla succeeds and location fails at noise70007. The example was the first pre-existing TEST row, not a selected best/worst clip.

![First fixed TEST recording](figures/square_first_test_demo.gif)

Interpretation: late offline overfitting is supported by the curves. Limited demonstration variety is a possible contributing factor, not a measured cause. Auxiliary interference with action-relevant features is a plausible explanation for the location deficit, not a proven mechanism: we did not log native/auxiliary gradient dot products, and we have only one training pair. Better position readout need not yield better grasping, action sequencing or recovery. Data/gradient audits passed, targets were independently reconstructed, logged losses/gradients and saved model weights were finite, native initialization/data order matched, and inference initial states/noise were reconciled. These checks reduce specific implementation concerns; they do not prove every aspect of the design is correct.

The native base objective is action + latent dynamics +0.04×SIGReg. Keep its components separate from the geometry head loss: the auxiliary encoder gradient has an adaptive cap, so there is no single fixed-weight scalar total representing all parameter updates. Raw validation SIGReg is much higher than training SIGReg, but this regularizer depends on batch distributions: validation batches are ordered within demonstrations while training batches are shuffled. That gap alone is not evidence of encoder collapse. Latent-dynamics error is in learned latent units, not physical-position units.

The next decision should target generalization and failed approach/grasp behavior, rather than assume more passes will help. An earlier endpoint is only a hypothesis from validation losses; any comparison needs a separate declared validation-only protocol, and existing TEST outcomes must not become a checkpoint-selection target. Independent training replicas are needed before treating the auxiliary deficit as reproducible. No new training, inference, TEST rerun or checkpoint promotion was launched for this diagnosis.

[Original complete result](SQUARE_REPORT.md) · [Recomputed metrics, source hashes and motion audit](evidence/modal/square-from-scratch-20261022-v1/diagnosis/metrics.json).
