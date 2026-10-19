# Three-seed reference, held-out data and first supervised pilot

Authorized by the user's “ok do it all” on 2026-10-19, following the three-step
proposal. This is not authorization to launch the final A/B/C/D study.

## Frozen scope before pilot results

1. Complete P evaluation seeds 0 and 1 for the two existing checkpoints. Reuse
   the seed-42 results, dataset, native evaluator and 50 episodes per seed.
   Fixed order: authors-0, ours-0, ours-1, authors-1. No training or valid-result retries.
2. Build Q with split seed 20261018 and 120/30/50 train/validation/test episodes.
   Group exact duplicates/known initial-state lineages, fit action statistics
   only on training rows and enforce rollout allowlists. Preserve source HDF5.
3. Run seed-7 A versus **B-oracle**, the plan's explicitly optional simulator
   geometry treatment, rather than claiming unreviewed proposals are human gold.
   The initial target is the visible tool bounding box from simulator geometry.
   Require restored-image and segmentation alignment checks before fitting.
   Annotated core B and human gold remain separate, uncompleted work.

Both pilot arms start from the same fresh initialization and use the same Q
sample order, four-crop bank, normalized actions, flow/dropout seeds and validation
action-loss checkpoint rule. The encoder remains the original final 192-D latent;
an auxiliary training-only head reads the current latent. No teacher is used.

Pilot limit: one discarded one-batch overfit diagnostic, then two fits, each
five epochs with at most 256 training batches per epoch, batch size 64, fp32,
learning rate 1e-4, one warmup epoch, original base-loss/SIGReg weights.
The auxiliary coefficient targets a 0.1 encoder-gradient ratio on a fixed
training diagnostic batch, clipped to [1e-4, 1]. No test metrics select weights.
Use 20 frozen validation initializations per fit, policy seed 70007. Test
initializations and test supervision remain sealed during pilot selection.
Short-fit control success is diagnostic, not evidence of final superiority.

## Resource reservation

- P reference: one L40S, 8 CPU cores, 96 GiB, function cap 2 hours, shared
  inference deadline 110 minutes; zero retries.
- Q preparation: CPU/software rendering, at most 4 cores / 16 GiB / 1 hour.
- Pilot: one L40S / 8 cores / 96 GiB, at most 90 minutes; zero retries.
- Do not overlap the two GPU jobs. No minimum idle GPU allocation.

Prices checked at [Modal pricing](https://modal.com/pricing) on 2026-10-19:
L40S $0.000542/s, CPU $0.0000131/core/s, memory $0.00000222/GiB/s.
Requested GPU-worker resources are approximately $3.096/hour. Reserve $15 for
this scope's requested compute, including startup and a small buffer. This is
a resource/time-based estimate, not a workspace-wide billing or storage cap.
Keep the project ledger independent of RLM jobs and ledgers.

## Required evidence

Source/checkpoint/data/split/statistics/label/crop hashes; zero overlap and
training-statistics isolation tests; frozen initialization IDs and source-state
hashes; actual label-source and alignment diagnostics; shared-initialization and
sample/crop trace equality; finite base/auxiliary losses and nonzero final-latent
gradients; strict reload and epoch-boundary checkpoint state; native rollouts,
learning curves and representative video evidence. Failed gates remain explicit.
