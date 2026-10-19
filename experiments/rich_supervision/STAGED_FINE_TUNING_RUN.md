# Warm predictor, matched labels and gradual unfreezing

Frozen before execution. The user said “let's do it” after the proposed staged
fine-tuning, matched-label training, ongoing gradient control and robot evaluation.
This is one bounded three-condition engineering comparison, not the final four-arm study.

## Questions and controls

Can gradual visual adaptation improve box prediction beyond the frozen policy,
and can it improve complete Tool Hang task success? Report these separately.

All three conditions start with the original completed 13-hour P policy and
the same already-trained predictor from `grounding-check-20261020-v1`:

- Policy SHA-256: `f6656e2cddeaf3879bad42fffff585238f1896347b8a46ba0d4f76627ac4c7e0`.
- Predictor SHA-256: `9ed23d1dbe4bdf732dcdb029a54ef29f770d564b8c5d5eb6b70f43ef098f26f9`.
- Original action normalization and native architecture stay intact. No box,
  simulator state, teacher or goal input is added to deployed policy inference.

| Condition | Policy training | Predictor training | Auxiliary encoder contribution |
|---|---|---|---|
| Frozen | None; original policy bytes preserved | Dense labeled batches | Zero |
| Ordinary | Full native base objective, LR 1e-5 | Same dense batches, encoder detached | Zero |
| Staged | Epoch 1 frozen; epochs 2–3 final image projector; epochs 4–5 projector, keypoint convolution and final ResNet block, LR 1e-6 | Same dense batches | Per-update gradient cap |

The staged policy/dynamics layers and earlier visual layers remain frozen.
The ordinary condition separates the effect of continued action training from
the proposed staged recipe. This is a recipe comparison; different trainability
and body learning rates prevent attributing any task gain to labels alone.

## Fixed training and measurement choices

- Reuse only the prepared 120-episode train and 30-episode validation groups.
  The P source already saw the released demonstration pool; validation here is
  familiar-data retention/adaptation, not unseen-demonstration generalization.
  Do not unlock or evaluate the separate fifty-episode test.
- Each condition gets five epochs × 256 steps, with the same 64-example native
  action stream and 32-example dense labeled stream at every step. Predictor:
  1,280 updates / 40,960 labeled-example presentations each. Policy updates:
  frozen 0; ordinary 1,280; staged 1,024, by design. Base-example presentations
  match even when the frozen condition only observes them without gradients.
- Dense labels: all 2,385 retained training tool boxes, center crop (11,11),
  deterministic matched sampling with replacement. Validation uses all 299
  retained boxes. Validate actual RGB identities, target transformations and
  prepared artifact hashes. Native action crops/sampling remain unchanged.
- AdamW/native weight decay; fresh optimizer state in every condition. Predictor
  starts at LR 1e-3. Body/predictor rates share native one-epoch-warmup/five-epoch
  cosine scaling. Both source and predictor state hashes must match across arms.
- Freeze BatchNorm running statistics in all three conditions; train affine
  parameters only when their containing module is unfrozen. This shared choice
  differs from the earlier full fine-tuning runs and is reported explicitly.
- Compute base gradients first. For staged training, choose the auxiliary
  encoder coefficient each update so its norm is at most 10% of the base norm,
  both over active encoder parameters and over the active final projector.
  Zero base norm means zero auxiliary encoder contribution. Keep predictor
  gradients unweighted in every condition. Apply the native norm-1 model clip
  and a separate norm-1 predictor clip after combination. The bound is on raw
  gradients, not Adam-preconditioned parameter displacement or a guarantee of retention.
- Log every update's raw-gradient statistics on the project Volume; preserve
  hashes, sampled traces and aggregate maximum/violation counts in Git.
  Verify frozen buffers/forbidden parameters stayed exact and native reload works.
- Measure native action-validation loss on the same fixed 2,048 rows and box
  IoU on all 299 retained validation labels before fitting and after every epoch.
- Evaluate only fixed final epoch-5 policies, unconditionally. No selection by
  box score, action loss or simulator outcomes. Record all outcomes/failures.
- Native robot evaluation: three policies × the same twenty previously frozen
  validation starts, policy-noise seed 70007, unchanged Tool Hang budgets and
  success predicate. Sixty rollouts are twenty unique starts, not sixty independent tasks.
  Never retry a valid task failure. Report paired outcomes and uncertainty plainly.
- Preserve all sixty videos. Show side-by-side inference and ten deterministic
  box previews: first two validation episodes, five uniformly spaced retained
  labels per episode. Do not choose previews by prediction quality or task success.
  The two animated robot previews use the first two frozen-manifest starts regardless of outcome.

## Runtime bound and evidence

One L40S / eight CPU / 96 GiB worker, sequential training/evaluation, 90-minute
function cap, 85-minute shared subprocess deadline, zero automatic retries.
Reserve approximately $6 requested compute; not a workspace billing/storage cap.
Rates checked on [Modal pricing](https://modal.com/pricing) on 2026-10-20:
GPU $0.000542/s, CPU $0.0000131/core/s, RAM $0.00000222/GiB/s. Requested
resources are about $3.096/hour, or $4.644 at the function cap, excluding image
build/startup outside the function, storage, egress and unrelated workspace costs.

Use a new LeWAM-only app and existing `lewam-rich-supervision-storage` Volume.
No RLM file, job, volume or budget-ledger changes. Commit/push this scope and
implementation before execution; preserve exact source/checkpoint/data hashes,
actual tests, gradient receipts, videos and a visual report, then commit/push results.

Human-gold/teacher supervision, new alignment/contact annotations, multiple
training seeds and the final study remain pending. A negative result is retained.
