# Q seed-7 pilot: vanilla and tool-box supervision

Both matched short fits completed **1,280 updates** (five epochs × 256 batches; 64 examples per batch).
A scored **0/20** and B-oracle **0/20**
on the same twenty validation initializations, policy seed 70007. **The 50 test episodes were not evaluated.**
These are engineering diagnostics after short training, not a final estimate of richer supervision's benefit.
The completed P model received 160,320 updates over 120 epochs; each Q pilot receives only
1,280 updates (about 0.8% of P's update count), with a different training/evaluation split.

![Learning curves, grounding check and actual native validation](figures/q_pilot_results.png)

| Arm | Native validation success | Selected epoch | Val action loss | Training CUDA peak allocated* |
|---|---:|---:|---:|---:|
| A | 0/20 (0%) | 5 | 0.56949 | 3.67 GiB |
| B-oracle | 0/20 (0%) | 5 | 0.57240 | 6.98 GiB |

*PyTorch allocator peak, including strict checkpoint reload; not host memory or total GPU process usage.
B-oracle retained its calibration graph through the first training forward, so this peak is not
a controlled steady-state memory comparison. The executed source snapshot is authoritative.
The best epoch is selected by validation action loss. Training and validation action loss use
the original native LeWAM objective; comparisons with P's full-length fit are not controlled.
Both models start fresh from an identical shared state, rather than fine-tuning P or the authors' release.

## What was verified

- Frozen whole-episode split: 120 train / 30 validation / 50 test. Training-only action statistics, identical four-crop bank, and equal per-epoch sample/crop hashes across A/B.
- Original native model and base objective unchanged. A never loads annotations. B-oracle adds a training-only head on the final image latent; the head is absent from deployed inference.
- The discarded eight-frame fit reduced mean auxiliary loss from 1.0166 to 0.4016; its weights were discarded before either arm.
- Auxiliary coefficient 0.0537404; calibrated encoder-gradient ratio 0.1000 on one fixed training batch (target 0.1). This is an initialization diagnostic, not a claim of constant gradient balance during training.
- B-oracle saw 3,245 retained labeled targets across the training updates; 98 training batches had no retained box. Validation IoU is weighted by valid labeled targets and is not a policy success metric. It uses 32 retained labeled rows in the fixed 2,048-row validation subset, rather than all 300 cached validation labels. Training target counts include repeated presentations across epochs.
- Strict native reload succeeded for both selected checkpoints, followed by actual simulator rollouts and all forty native videos. No boxes, simulator state, teacher or goal image is a deployed policy input.

Box targets are privileged simulator geometry, validated against restored scene images.
They are **not human-reviewed gold annotations**; core annotated-B gates remain pending.
The Q pilot is a separate protocol from the P full-pool reference. One short training seed and
twenty validation episodes cannot establish a generalization gain or a negative result for longer training.
The runtime emitted cuBLAS and memory-efficient-attention nondeterminism warnings: matched initial states, crop traces and
scoped random seeds do not establish bitwise GPU replay. All outcomes, including failures, are retained. No valid failed rollouts were retried.

## Watch the inference

[Open the local paired viewer](http://127.0.0.1:4174/): all forty agent-camera recordings,
episode selection, outcome filters, playback speed and paired seeking. Native videos contain
dataset/goal reference panels; the viewer crops those away because they are not TC policy inputs.
Recorded playback seconds are not model-only inference latency.

Outcome groups: Both succeed: 0, A only: 0, B-oracle only: 0, Both fail: 20.
Illustrative previews are the first index in each nonempty group, in the fixed order
both succeed / A only / B-oracle only / both fail, limited to two previews.
A is left and B-oracle right, **8× recorded playback**, stopping at the shorter recording.

**Both fail · episode_00000 · index 0**

![Actual paired inference](figures/q_pilot_pair_0.gif)

## Evidence and persistent artifacts

- [Complete run receipt](evidence/modal/q-pilot-seed7-20261019-v1/q_pilot/summary.json), [matched A training](evidence/modal/q-pilot-seed7-20261019-v1/q_pilot/A/outcome.json), [B-oracle training](evidence/modal/q-pilot-seed7-20261019-v1/q_pilot/B-oracle/outcome.json).
- [Overfit gate](evidence/modal/q-pilot-seed7-20261019-v1/q_pilot/overfit/overfit.json), [gradient calibration](evidence/modal/q-pilot-seed7-20261019-v1/q_pilot/B-oracle/gradient_calibration.json).
- [A exact validation allowlist](evidence/modal/q-pilot-seed7-20261019-v1/q_pilot/A/allowlist_receipt.json), [B-oracle allowlist](evidence/modal/q-pilot-seed7-20261019-v1/q_pilot/B-oracle/allowlist_receipt.json).
- [Frozen Q preparation](Q_PIPELINE_REPORT.md), [three-seed P reference](THREE_SEED_REFERENCE.md).
- Source/checkpoint/video SHA-256 manifests are preserved with each run. Shared initial state: `936e254eb4eab055d1e5605af9c3b00f009374c9ce6c739e5153bd53f5f26504`.
- A selected checkpoint SHA-256: `b90ebc4a1515c32193fa92f0eddb1cfbe011a2445e264fbcafa1ac3d7c0eb9fb`.
- B-oracle selected checkpoint SHA-256: `cdf2ebb37156fa1f93fcf1a4e9647ea9b5d933f433f8fa8f47983dce3310de91`.
- Modal Volume `lewam-rich-supervision-storage`: run evidence `/results/rich_supervision/modal/q-pilot-seed7-20261019-v1/q_pilot/`; checkpoints `/vol/lewam/checkpoints/q_A_seed7_q-pilot-seed7-20261019-v1` and `/vol/lewam/checkpoints/q_B_oracle_seed7_q-pilot-seed7-20261019-v1`; videos at each outcome's `video_dir`.
- Persistent viewer `/artifacts/q_pilot_inference/q-pilot-seed7-20261019-v1/`; local `/home/hero/lewam_richer/artifacts/q_pilot_inference`. Serve with `python -m http.server 4174 --bind 127.0.0.1 --directory /home/hero/lewam_richer/artifacts/q_pilot_inference`.

Full-length Q training, teacher supervision, human gold annotation, multiple training seeds,
and the final four-arm study remain pending. A later test unlock requires a dated frozen study lock.
