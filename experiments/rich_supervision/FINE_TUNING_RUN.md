# Fine-tune the completed 13-hour model: first matched experiment

Authorized by the user's “ok let's do that” on 2026-10-19, explicitly accepting
fine-tuning two copies of our trained model: ordinary continued training versus
continued training with simulator-derived tool-location supervision.

This is a separate `FT_from_P` experiment. The original P checkpoint already
trained on samples from the full 200-demonstration pool. Reusing the Q partition
membership does not undo that exposure. The 20 comparison starts are previously
seen during pretraining; results describe retention/improvement in this runtime,
not unseen-demonstration generalization. The 50 Q test episodes remain unopened
for this experiment and no Q test unlock is created. Core human-gold B is pending.

Frozen first-run settings, declared before any new GPU result:

- Source `p_tc_seed42-20261019-v1/lewam_best.pt`, SHA-256
  `f6656e2cddeaf3879bad42fffff585238f1896347b8a46ba0d4f76627ac4c7e0`.
- Strictly load the full trained policy/encoder state into both arms. Preserve
  the source checkpoint's action mean/std and architecture. Do not refit these
  statistics or copy the pretrained optimizer moments.
- A: ordinary continued LeWAM training. B-oracle: same base objective plus a
  training-only tool-box head on the final image latent. Boxes are simulator
  geometry, not human annotation. No box/state/teacher/goal input at deployment.
- Update both entire policies. Fresh AdamW, learning rate 1e-5 (one tenth of
  original training), original weight decay/base-loss/SIGReg weights, fp32,
  one warmup epoch and native cosine schedule.
- Training seed 7, auxiliary initialization 9007, same fixed crop bank and
  sample/crop/flow-noise schedules. Use only the existing 120 training episodes
  for the additional fitting; the 30-episode validation group supplies the
  fixed 2,048-row action-loss subset and checkpoint selection.
- 20 epochs × 256 batches = **5,120 updates per arm**, batch size 64. No search
  over seeds, coefficients or rollout subsets. Calibrate auxiliary coefficient
  once at the trained initialization to an encoder-gradient ratio of 0.1,
  clipped to [1e-4, 1]. Restore the pretrained state after calibration.
- Select the best post-update epoch by the fixed validation action loss, from
  epochs 1–20. Record zero-update loss separately. Do not select by task success.
- Fixed order: unchanged source checkpoint on the existing 20 validation starts,
  then A fit/evaluation, then B-oracle fit/evaluation. All three use identical
  initializations, native budgets/success predicate and policy seed 70007.
  Compare all 60 rollouts, including failures; never retry valid failed episodes.
- CPU checks must demonstrate actual pretrained loading, preserved normalization,
  identical disabled-auxiliary base loss/gradients and a nonzero auxiliary gradient
  reaching the final latent. Matching hashes/trace equality are checked after fits.
- Save immutable source snapshots, config/data/weights/checkpoint/video hashes,
  full optimizer/RNG state, native outcomes, learning curves and paired inference.
  The original checkpoint and earlier experimental results are preserved.

One L40S / 8 CPU / 96 GiB worker, sequential phases, 90-minute function cap,
85-minute shared subprocess deadline, no automatic retries, no idle GPU deployment.
CPU validation: 4 cores / 16 GiB, 10-minute cap. Reserve an estimated $8 of
requested compute for this first run; this is not an account billing/storage cap.
Rates reused from the same-day [Modal pricing check](https://modal.com/pricing):
L40S $0.000542/s, CPU $0.0000131/core/s, RAM $0.00000222/GiB/s.
The requested GPU resources cost approximately $3.096/hour; actual invoice
charges, storage and egress are not measured. RLM files, volumes and ledgers remain separate.

This authorization does not launch a new from-scratch Q fit, four-arm study,
teacher workload, or further hyperparameter search. Finish the bounded comparison,
report its actual outcomes and stop the worker.

## Launch evidence

CPU validation `ft-checks-20261019-v1`: twelve tests passed; strict pretrained
loading and real-data disabled-auxiliary gradient equality passed. Source state
hash differs from the fresh pilot's state; the source checkpoint is actually loaded.

GPU run `ft-from-P-seed7-20261019-v1` started on Modal after the CPU gate.
App `ap-fl9ofg2IA7fylESVwhmRF0`, call `fc-01M5AQEDYKZKEHSR6H7Y3MNEDN`.
Source and call receipts are under `evidence/modal/ft-from-P-seed7-20261019-v1/`.
Persistent results: `lewam-rich-supervision-storage`,
`/results/rich_supervision/modal/ft-from-P-seed7-20261019-v1/fine_tuning/`.
No result is claimed by this launch record.

## Final-epoch diagnostic addendum (before supervised task outcomes)

At ordinary epoch 20 and supervised epoch 16, the fixed action-loss rule selects
epoch 1 for both runs. That means the primary policy checkpoints have only 256
additional updates, even though both fits perform 5,120 updates. To make the
full-budget fine-tuning outcome visible, also evaluate both **fixed epoch-20**
checkpoints on the exact same twenty starts, after the primary GPU job stops.

This adds no training, new seed, coefficient search or retry of a valid failure.
The originally declared selected-checkpoint comparison remains primary. Report
all five policy versions (original; selected A/B; final A/B), regardless of the
result, and do not choose a winner by inspecting these task outcomes. Explicitly
label final-epoch results as a secondary diagnostic; all checkpoint evaluations
share starts and are correlated. The demonstration pool was seen in pretraining.

Bound the evaluation-only worker to 40 minutes on one L40S / 8 CPU / 96 GiB,
zero retries, and no GPU overlap. The original estimated $8 requested-compute
reservation covers this addition at the same-day rates; it is not an invoice cap.
No Q test unlock, additional fitting or further search is authorized by this addendum.

## Completed outcomes

The primary run and final-epoch diagnostic completed with all native commands successful.
Original: 16/20. Action-loss-selected epoch-1 policies: A 17/20, B-oracle 15/20.
Fixed epoch-20 policies: A 16/20, B-oracle 14/20. The original source weights are
unchanged, both workers stopped, and all 100 native recordings persist.
The two checkpoint comparisons reuse twenty starts and are correlated; they do
not establish an independent training-seed or unseen-demonstration result.
See [the complete visual report](FINE_TUNING_REPORT.md).
