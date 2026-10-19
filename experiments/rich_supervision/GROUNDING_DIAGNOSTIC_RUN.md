# Pretrained grounding learning check · declared before execution

Authorized by the user's “ok let's do that” after the proposed box-learning,
overlay, gradient-interaction and separate-learning-rate diagnostics.

This is a diagnosis of the existing tool-box objective, not a robot-success
benchmark or a new full training study. Preserve the earlier negative results.

## Frozen design

- Source: original completed P checkpoint `p_tc_seed42-20261019-v1`, SHA-256
  `f6656e2cddeaf3879bad42fffff585238f1896347b8a46ba0d4f76627ac4c7e0`.
- Reuse the verified `q-prepare-20261019-v4` train/validation labels and split.
  Use no test labels or episodes. Source pretraining saw this demonstration pool;
  validation is not unseen-data generalization.
- Cache final 192-dimensional image latents with the source in eval mode,
  fixed center crop (11,11), all retained labeled train/validation frames.
  Check every source RGB hash and verify extraction leaves source weights and
  buffers unchanged. Save cache hashes and persistent locations.
- Small-set memorization: fixed eight train frames, first retained label in each
  of the first eight distinct episodes. Freeze the encoder; train identical new
  heads for 1,024 updates at 1e-5 and 1e-3. Report both unconditionally. A loss
  drop of at least 50% is a diagnostic learning gate, not task success.
- Frozen probes: all retained labeled training frames, matched 64-example
  sampling with replacement, 1,024 updates at 1e-5, 1e-4, 1e-3. Identical head
  initialization seed 9007. Report all fixed final heads; do not select by robot
  outcomes. Unweighted grounding loss, AdamW/native weight decay, no LR decay.
- Joint comparison: three copies of the same pretrained policy, body LR 1e-5;
  ordinary training, original head LR 1e-5, separate head LR 1e-3. Each gets five
  epochs × 256 batches × 64 examples (1,280 updates). Keep the existing uniform
  sparse sampler, matched sample/crop/noise seeds, losses, 0.1 initial gradient
  calibration target, and native one-epoch-warmup/five-epoch-cosine schedule.
  This schedule differs from the earlier 20-epoch run. Save all final weights;
  do not carry frozen-probe heads into joint fits.
- Observe base versus weighted auxiliary encoder/projector gradients before
  clipping at the first four updates and every 128th update. Log norms, ratios,
  cosine and actual optimizer group rates. These are raw loss gradients, not
  Adam parameter displacement. Null cosine means a zero-norm branch, not conflict.
- Show all learning curves, fixed final action-validation loss, box IoU on the
  existing 32 labeled validation rows and independently on all retained cached
  validation labels. Use fixed eight distinct-episode validation previews with
  correct and predicted boxes, no success-based case selection.
- No policy rollout, teacher, human gold, new data, annotation expansion, test
  unlock, deployment or long training. Better box prediction alone cannot
  establish a robot-task improvement.

## Runtime and provenance

One L40S / eight CPU / 96 GiB worker, sequential phases, 40-minute function cap,
35-minute diagnostic-process cap, zero automatic retries. Reserve approximately
$3 requested compute, not a workspace billing cap. At the [Modal rates checked
2026-10-20](https://modal.com/pricing), requested resources are about $3.096/hour;
the function cap is about $2.064 before image build/startup/storage/egress.

Use separate LeWAM app `lewam-grounding-learning-diagnostics` and existing LeWAM
volume. RLM work, volumes and ledgers are untouched. The old author-evaluation
app `ap-4ukIG65nofXVNbjl2yN8Iz` was found in a failed-import state with no running
containers and stopped before this work; it supplied no new results.

Separate parameter groups use the existing optimizer interface documented by
[PyTorch 2.8](https://docs.pytorch.org/docs/2.8/optim.html#per-parameter-options).
This makes a learning-rate comparison possible; it is not evidence that a higher
head learning rate will improve this task.

Commit/push the frozen scope and implementation before the run; retain executed
sources, hashes, failures and receipts, then commit/push the visual results.

## Inference-only gallery supplement · declared while the ordinary joint fit was finishing

The first-frame previews mainly show the initial table scene. Before either
supervised joint outcome is available, also declare a separate phase gallery:
first two validation episodes by frame order, five uniformly spaced retained
center-crop labels per episode. Show slow/fast frozen-head and joint-final
predictions on all ten frames. This supplements the original sixteen previews;
it changes no fitting, metric, selection or earlier comparison.

Use one CPU-only 4-core / 16-GiB / five-minute worker, zero retries, no GPU,
no new head fit and no simulator rollout. Requested compute at the same rates
is at most about $0.027, excluding image build/startup/storage/egress. Keep this
within the original approximate $3 diagnostic reservation.
