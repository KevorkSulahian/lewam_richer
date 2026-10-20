# Coverage, repeatability and training-duration study

The user authorized all three diagnostic steps on 2026-10-20 ("do all 34",
interpreted in context as all three). This is a new bounded engineering study,
not a relaunch of completed pilots or the final four-arm study.

1. Audit every recorded state in the existing 120 training and 30 validation
   demonstrations, including endings. Never reconstruct labels for the 50 test
   demonstrations. Record geometry, bilateral-contact, assembly, hanging, and
   three-consecutive-recorded-state success proxies; do not invent future values
   in the last two rows. Compare original sparse-cache counts with full-trajectory
   counts and new selected rows. Select unique train rows using uniform coverage,
   the last 24 eligible frames, up to 12 positives per target per episode, and up to
   eight transitions with two neighboring frames each side. Validation selection
   uses only 20 uniform frames and the last ten eligible frames, without label
   balancing. Use each binary loss only if the selected training rows contain at
   least 25 positives, 25 negatives, and positives from five different episodes.
   Mask unsupported targets in every checkpoint. Retain all raw labels/counts.
   Recheck exact source-image hashes and the existing simulator alignment gate;
   additionally render representative early/middle/late training states against
   recorded RGB before fitting (same conservative error gates as Q). Explicitly
   retain the robosuite 1.4.1 metadata / 1.5.1 reconstruction limitation.
2. Create a separately named controlled evaluator: seeded simulator constructors
   and resets, deterministic Torch kernels, TF32 disabled, eight intra-op / four
   inter-op threads. Each episode/replan gets its own action-noise seed derived
   from immutable episode identity, flow seed and replan index; draws do not
   depend on which other episodes have stopped. Native policy/history/action
   decoding, simulator task-success predicate, initial states and per-start
   budgets remain in use. This changed stochastic protocol is a diagnostic,
   not a retroactive repair or replacement of historical native scores.
   All thirty validation starts are included (ten not previously in the pilot).
   Evaluate frozen P twice at seed 70007 in fresh single-use workers and once at
   170007. Compare complete active action/state and input/noise traces. Regardless
   of score, proceed to fitting only if the duplicate controlled traces are exact.
   If not exact, preserve divergence and diagnose before dependent training.
3. One seed-7 task-supervised, frozen-P-anchored fit from the original P checkpoint,
   with the same warm box head. Preserve pretrained normalization, frozen batchnorm
   buffers, 10% raw auxiliary-gradient cap, anchor weight 1, task coefficient .1,
   action batch 64 and auxiliary batch 32, 256 batches per epoch. Train twenty
   epochs and save fixed snapshots at 5, 10 and 20 (no rollout-based selection).
   Heads only in epoch one; projector in epochs two/three; projector, kp_conv and
   final ResNet block thereafter. Action decoder stays frozen. Constant body LR
   1e-6 and head LR 1e-3 after the head warmup, with no horizon-dependent decay:
   the short snapshot is the exact prefix of the longer trajectory. This tests
   duration for this constrained recipe, not unrestricted full-policy capacity.
   Here an epoch is a fixed 256-minibatch block, not a full pass over every row.
   Twenty blocks present 327,680 action examples and 163,840 task-label examples;
   repeated presentations are not new independent frames or demonstrations.
   Evaluate each snapshot at both declared flow seeds on the same thirty starts:
   180 trained-policy rollouts plus 90 frozen/reference rollouts = 270 total.
   Primary duration comparison is epoch 20 versus epoch 5; epoch 10 is diagnostic.

All models already saw this demonstration pool during P pretraining. These are
familiar-data validation diagnostics; ten additional starts are new only to this
rollout pilot. Repeated noise seeds are not independent model-training seeds.
No sealed test access, external-data acquisition, or success claim from proxy loss.

## Execution bounds and evidence

Dedicated LeWAM Modal volume and ledger only, no RLM resource changes. One L40S at
a time, 8 CPU and 96 GiB. Audit max 20 minutes; one fit max 45 minutes; nine evaluation
calls max 20 minutes each. Total requested-function proxy at the previously retained
$0.00085992/s is at most $12.65; reserve $15, excluding build/startup/storage/egress.
Zero automatic retries, single-use stage markers, child timeouts, no score-driven
reruns. A failed gate stops dependent work and needs a separately recorded repair.
Commit/push executable milestones before running; snapshot exact executed sources.
Record data/label/checkpoint/source hashes, all learning/gradient curves, native
recordings and independent persistent-artifact verification. Keep bulky arrays,
models and videos on the project Volume; commit concise receipts and scientific
figures. Verify workers stop and publish the final visual report and commit link.

## Recorded orchestration continuation

Both frozen seed-70007 calls completed successfully at 21/30. Their complete trace
NPZ SHA-256, noise/proposal JSON SHA-256, initial fields and all thirty video files
match exactly across two physical L40S GPUs. Before the CPU comparison call could
be submitted, Modal returned `ConflictError: The app is stopped or disabled`.
No comparison-call receipt or remote start marker was created; no fit began.
Preserve these two valid evaluations and their original source snapshots. Resume
only the CPU equality check, the declared second flow seed, the one duration fit,
and its six declared evaluations. No scored call is repeated.

A detached remote controller (1 CPU, 2 GiB, max four hours, no retry) keeps this
sequential continuation alive if the local client disconnects. It has no GPU and
submits only one child at a time. At the retained CPU/RAM resource proxy its bound
is $0.249; the unchanged $15 reservation covers this and the original $12.65 child
bound. Preserve controller call receipts/cost separately. All training and scored
stage markers remain single-use. This repairs orchestration, not evaluation data.
