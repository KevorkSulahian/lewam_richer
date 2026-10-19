# Q data pipeline and simulator-supervision validation

The controlled pipeline is frozen and verified. No pilot training or held-out test result is claimed by this preparation report.

![Frozen splits and alignment checks](figures/q_pipeline.png)

| Partition | Whole episodes | Oracle tool labels | Uses |
|---|---:|---:|---|
| Training | 120 | 2,400 | Base and auxiliary fitting; action normalization |
| Validation | 30 | 300 | Pilot decisions and checkpoint selection |
| Sealed test | 50 | 0 | Final study only, after a protocol lock |

Action statistics use exactly **56,849 training rows** and zero validation/test rows.
The split seed is 20261018. Exact duplicate initial RGB, states and trajectories are grouped;
the 200 observed groups have maximum size 1.
Unrecorded collection lineage remains unknown. Original HDF5 bytes are preserved.

All source frames have a stable four-crop bank: center plus three distinct hash-selected offsets.
Paired arms use the same stateless sample/epoch/frame-slot crop schedule. Validation uses center crops.
Labels join by source dataset, episode, frame, camera and RGB hash; boxes are transformed into the exact crop.
Fully hidden or unknown objects are never converted into absence labels.

## Why the first pilot is B-oracle

The plan permits a separately named simulator-geometry variant. This first A/B-oracle pilot
uses the visible **tool** bounding box from mapped MuJoCo geometries, without a teacher or human-label claim.
Core annotated B and human-reviewed gold remain separate work; their quality gate is not marked passed.
The auxiliary head reads the same final image latent used by the policy and is omitted during inference.

The renderer passed unchanged, predeclared checks on 40 fixed train/validation frames:

- Median full-image RGB error: **3.45/255**.
- Median RGB error over visible tool pixels: **1.41/255**.
- Repeated state restoration: **pixel-exact** on this pinned runtime.
- Training-only orientation calibration: no vertical flip.

![Source images, oracle boxes and restored simulator images](figures/q_oracle_alignment.png)

The first preparation failed because MuJoCo's default renderer showed robot collision meshes.
Matching robosuite's visual-only geometry groups fixed this without changing thresholds.
A second attempt completed labels but failed optional cleanup. V3 corrected cleanup and passed; V4 also hides diagnostic end-effector sites before freezing the final target cache.
Those earlier attempts are preserved and were not used to train any model.

## Executed checks

The local suite passes **72 tests**; Torch integration is explicitly skipped in the lightweight local environment.
The pinned Modal runtime passes **10 Q tests**, including the four Torch checks.
Its real-data native-model smoke used rows [681, 712]:

| Invariant | Measured result |
|---|---|
| Shared initial model weights | Identical hashes |
| Disabled auxiliary base losses | 2.80414009 in both paths |
| Largest disabled-mode base-gradient difference | 0.0 |
| Box-loss gradient norm at final latent projector | 0.588391 |
| History/future image shape | Two history frames and one future target; 202px crops |
| Cross-partition evaluation | Rejected by the Q allowlist |
| Final test access during pilot | Rejected without a study lock |

The upcoming GPU gate is a discarded one-batch overfit, followed by A and B-oracle seed-7 short fits,
with 20 fixed validation starts each. Shared initialization, sample/crop traces and update counts
must match. The original P checkpoint cannot substitute for Q-A because it was trained on the full episode pool.

## Evidence and persistent artifacts

- [Preparation manifest](evidence/modal/q-prepare-20261019-v4/q_prepare/manifest.json),
  [split](evidence/modal/q-prepare-20261019-v4/q_prepare/split.json),
  [training-only statistics](evidence/modal/q-prepare-20261019-v4/q_prepare/action_statistics.json).
- [Alignment measurements](evidence/modal/q-prepare-20261019-v4/q_prepare/oracle_alignment.json),
  [real-data native-model smoke](evidence/modal/q-tests-20261019-v4/q_validation/real_data_smoke.json),
  [Torch test receipt](evidence/modal/q-tests-20261019-v4/q_validation/q_tests_command.json).
- Split content SHA-256: `80e191299d271c2cc6d1763e6199fbfab566afacb5bf8469a834fa95d5fbdc9e`.
- Modal Volume: `lewam-rich-supervision-storage`, `/q/q-prepare-20261019-v4/`.
  Labels, crop arrays and original data remain outside Git. Their hashes are in the manifest.
