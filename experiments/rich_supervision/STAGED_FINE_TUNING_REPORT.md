# Staged fine-tuning: box prediction and complete robot tasks

All three conditions start from our completed 13-hour policy and the same trained box predictor.
Each predictor gets the same 40,960 labeled-example presentations. This removes the earlier
dense-versus-sparse label mismatch. The frozen policy remains byte-for-byte unchanged.

**Measured task difference:** staged minus frozen **-1/20 tasks (-5 percentage points)**;
staged minus ordinary **+1/20 tasks (+5 percentage points)**.
These are one-seed engineering results on twenty familiar starts, not a robust method-level conclusion.

**Observed replay limitation:** the unchanged frozen policy scored 13/20 here versus 16/20 in the
earlier same-start reference. A [read-only audit](evidence/modal/staged-dense-seed7-20261020-v1/staged_comparison/reference_replay_audit.json)
confirmed identical checkpoint bytes, semantically identical model/evaluation configurations,
the same dataset-start manifest and the same nominal flow seed. Three outcome flags changed;
the first recorded agent frame for start 1 was pixel-identical. The cause is unresolved.
This is evidence of run-to-run evaluation variation, so current within-run differences remain provisional.
Neither the earlier nor current valid reference was discarded or repeated to select a favorable baseline.

| Fixed final policy | Complete task success | Box IoU · all 299 validation labels | Action-validation loss | Policy updates |
|---|---:|---:|---:|---:|
| Frozen policy | 13/20 (65%) | 0.752 | 0.27829 | 0 |
| Ordinary fine-tuning | 11/20 (55%) | 0.753 | 0.28043 | 1,280 |
| Staged visual fine-tuning | 12/20 (60%) | 0.754 | 0.27797 | 1,024 |

All predictors receive 1,280 updates. Box IoU measures localization, not task completion.
The source model already saw the released demonstration pool during its original training.
These starts are excluded from additional fitting, but this is not unseen-data generalization.
The separate fifty-episode test was not unlocked or evaluated.

![Measured outcomes and learning curves](figures/staged_results.png)

## What changed

- Frozen: original policy unchanged; its box predictor continues learning.
- Ordinary: full native action/dynamics/regularization objective updates the policy at initial LR 1e-5.
  Its predictor learns from detached image features and cannot update the policy.
- Staged: epoch 1 policy frozen; epochs 2–3 final image projector; epochs 4–5 projector,
  keypoint convolution and last ResNet block. Initial body LR 1e-6; policy/dynamics layers remain frozen.
- All predictors start from the same learned weights at LR 1e-3. All rates follow the same five-epoch
  cosine schedule. BatchNorm running statistics are frozen in every condition. Action and label sample
  schedules match. Different policy update counts/trainability/rates are deliberate; this is a recipe
  comparison, not an isolated estimate of the benefit of labels alone.
- The staged auxiliary gradient is capped at 10% of the base gradient each active update, over both
  active encoder and final-projector parameters. Independent full-trace readback verified **1,024/1,024**
  active updates; maxima encoder **0.100000**, projector **0.100000**.
  Predictor gradients remain unweighted. These are raw gradients before clipping, not Adam parameter
  displacement or a guarantee of unchanged behavior.
- Every frozen buffer and parameter forbidden by the schedule stayed exact. All final policies pass
  strict native reload and retain the source action units. Policy execution uses scene images only;
  the predictor/boxes/simulator state are not inference inputs.

## Watch every actual inference

[Open all sixty recordings](http://127.0.0.1:4176/): frozen, ordinary and staged side by side,
with task-start selection, outcome filters, synchronized playback, seeking and speed selection.
All three use the same twenty initializations, policy seed 70007 and native simulator budgets.
Sixty recordings represent **twenty unique starts**, not sixty independent tasks.

The two animated previews use the first two frozen-manifest starts, regardless of outcome.
Playback is 8× recorded video and
stops at the shortest recording. All failures remain in the complete viewer.

**Start 1 · episode_00000 · frozen / ordinary / staged**

![Actual inference](figures/staged_inference_start_0.gif)

**Start 2 · episode_00025 · frozen / ordinary / staged**

![Actual inference](figures/staged_inference_start_1.gif)

## The same tool-box frames

![Correct and predicted boxes](figures/staged_box_predictions.png)

Ten fixed frames: first two validation episodes, five uniformly spaced retained labels each.
All three prediction arrays are preserved; the figure compares frozen and staged against correct geometry.
These are simulator visible-geometry boxes, not human gold, teacher labels or contact/alignment supervision.

## Paired task outcomes

| Comparison | Both succeed | Reference only | Staged only | Both fail | Exact paired two-sided p |
|---|---:|---:|---:|---:|---:|
| staged vs frozen | 9 | 4 | 3 | 4 | 1.000 |
| staged vs ordinary | 5 | 6 | 7 | 2 | 1.000 |

The exact paired test conditions on discordant starts. It is exploratory: the starts are a small fixed
validation set, the two comparisons share one candidate, and training seeds were not replicated.
The observed unchanged-reference replay variation is an additional limitation on causal interpretation.
It does not establish unseen-task performance, simulator-version robustness or a general method ranking.
No checkpoint was chosen after inspecting task outcomes; every evaluated policy is fixed final epoch 5.

## Evidence and persistent storage

- [Declared scope](STAGED_FINE_TUNING_RUN.md), [complete measurements](evidence/modal/staged-dense-seed7-20261020-v1/staged_comparison/summary.json),
  [executed sources](evidence/modal/staged-dense-seed7-20261020-v1/source_manifest.json), [renderer and video receipts](evidence/modal/staged-dense-seed7-20261020-v1/staged_report_build.json).
- Original policy SHA-256: `f6656e2cddeaf3879bad42fffff585238f1896347b8a46ba0d4f76627ac4c7e0`. Initial predictor SHA-256: `9ed23d1dbe4bdf732dcdb029a54ef29f770d564b8c5d5eb6b70f43ef098f26f9`.
- Final policy hashes: frozen `f6656e2cddeaf3879bad42fffff585238f1896347b8a46ba0d4f76627ac4c7e0`, ordinary `52176f829560d596aa3208efeaebde86d99b0beb327f39f6fafeb9de9f1e52a6`, staged `adb0deca6b44ea4bfcbb5cf9f5801bddfbb55fdcd737a5d120a25c0c417d6cfd`.
- Modal Volume `lewam-rich-supervision-storage`: results `/results/rich_supervision/modal/staged-dense-seed7-20261020-v1/staged_comparison/`;
  checkpoint and video paths are in each outcome. Full update traces and binary datasets/models remain outside Git.
- Local viewer `/home/hero/lewam_richer/artifacts/staged_inference`; persistent viewer `/artifacts/staged_inference/staged-dense-seed7-20261020-v1/`.
- [Compute estimate](evidence/modal/staged-dense-seed7-20261020-v1/staged_comparison/compute_estimate.json) is a requested-resource proxy, not an invoice.
  RLM jobs, files, volumes and budget ledgers remain separate. No valid task failure was retried.

New relation/contact labels, teacher/human-gold supervision, multiple training seeds and the final study remain pending.
