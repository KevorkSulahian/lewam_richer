# Fine-tuning the model we already trained

We continued training **two copies of our completed 13-hour LeWAM model**. Both load its full learned weights.
One receives ordinary continued training; the other also learns the tool's location from simulator-derived boxes.
The original trained checkpoint is preserved and evaluated on the same twenty starts.

**Primary, action-loss-selected checkpoints:** Extra tool supervision completed 2 fewer tasks than ordinary fine-tuning.

**Secondary, fixed final epoch:** At the fixed final epoch, extra supervision completed 2 fewer tasks than ordinary fine-tuning.

This is one fine-tuning seed and twenty paired starts, reused across checkpoint versions. It is not a robust method-level result.

| Model | Completed tasks | Additional updates in evaluated weights | Evaluated epoch | Validation action loss |
|---|---:|---:|---:|---:|
| Original trained model | 16/20 (80%) | 0 | — | 0.27829 |
| Ordinary fine-tuning | 17/20 (85%) | 256 | 1 | 0.28186 |
| Extra tool supervision | 15/20 (75%) | 256 | 1 | 0.28191 |
| Ordinary fine-tuning · fixed final epoch | 16/20 (80%) | 5,120 | 20 | 0.28497 |
| Extra tool supervision · fixed final epoch | 14/20 (70%) | 5,120 | 20 | 0.28509 |

![Actual task outcomes and learning curves](figures/finetuning_results.png)

## What these results mean

The meaningful comparison is **extra supervision versus ordinary fine-tuning**, with equal data and training budget.
The unchanged checkpoint shows whether either version retained or improved the original task performance.
Each fit runs 5,120 updates, but the evaluated checkpoint can come from an earlier epoch selected
by validation action loss. The selected checkpoint has received 256 × its selected epoch additional updates.
The primary difference between the fine-tuned versions is **-10 percentage points** on these twenty starts.
The fixed final-epoch difference is **-10 percentage points**. These evaluations are correlated;
there are twenty unique starts, not one hundred independent demonstrations.
The earlier 78% figure averaged three different fifty-episode draws; compare these models using the new
same-start table above. Lower action loss and better box IoU are diagnostic signals, not task success.

The source checkpoint already trained on the released 200-demonstration pool. The twenty starts therefore
are **previously seen during pretraining**. We exclude them from additional fitting, but that does not undo
the original exposure. This experiment measures changes on familiar demonstrations in this simulator runtime;
it does not establish generalization to unseen demonstrations. The separate fifty-episode Q test is not evaluated.

## Why also evaluate the final epoch?

The action-loss rule selected early checkpoints. We added an evaluation-only diagnostic of both
fixed epoch-20 weights so that the full 5,120-update outcome is visible. This addendum was declared
before the supervised task outcomes were available. It adds no training or valid-failure retries.
All five policy versions are reported; the originally declared selected-checkpoint comparison remains
primary. We do not select a winner or revise the checkpoint rule using these task outcomes.

## What changed during fine-tuning

- Both full policies, including their encoders, were updated for 20 epochs × 256 batches = **5,120 optimizer updates**, 64 examples per batch.
- Fresh AdamW at 1e-5, one tenth of the original training learning rate, with matched native base losses, crop schedules and sample order. Pretraining optimizer moments are not resumed.
- The trained checkpoint's architecture and action scaling are preserved. The additional fitting uses the existing 120-episode training group; the fixed 2,048-row validation subset selects a post-update checkpoint from epochs 1–20.
- Source-state hashes and every epoch's sample/crop traces match across both copies. Their zero-update validation action losses match within 1e-6.
- Extra supervision uses a training-only box head on the policy's final image latent. Its initial auxiliary coefficient is 0.0704397, with calibrated encoder-gradient ratio 0.1000. No teacher or human-gold annotation is used.
- At the final training epoch, box validation IoU is 0.141 on 32 retained labeled rows in the fixed subset. This is not an audit of every cached validation label.
- Both selected checkpoints passed strict native reload. All deployed policies receive only scene observations; no boxes, simulator state or goal image are added to policy inputs.

Native task success is the complete Tool Hang task. All one hundred outcomes, including failures, are preserved.
One training seed and one policy-noise seed do not establish seed robustness. Scoped RNG and matching data hashes
do not establish bitwise GPU replay; any runtime nondeterminism warnings remain in command receipts.

## Watch the real inference

[Open all one hundred recordings](http://127.0.0.1:4175/), with the original model, ordinary fine-tuning and extra
supervision side by side. Switch between selected checkpoints and fixed final-epoch checkpoints, with task-start selection, outcome filters, seeking and playback speed.
The viewer crops to the agent camera; dataset/goal reference panels are not policy inputs.
Recorded video seconds are not model-only inference latency.

Primary paired counts: Both succeed: 12, Ordinary only: 5, Extra supervision only: 3, Both fail: 0.
Final-epoch paired counts: Both succeed: 13, Ordinary only: 3, Extra supervision only: 1, Both fail: 3.
The previews show the fixed final-epoch diagnostic and are chosen deterministically: first start in each nonempty group, ordered extra-only,
ordinary-only, both succeed, both fail, limited to two. All three recordings are shown in that order:
original / ordinary fine-tuning / extra supervision. Playback is **8× the recorded video**, stopping at the shortest recording.

**Final epoch 20 · Extra supervision only · episode_00155 · start 16**

![Actual inference](figures/finetuning_final_start_15.gif)

**Final epoch 20 · Ordinary only · episode_00061 · start 5**

![Actual inference](figures/finetuning_final_start_4.gif)

## Exact evidence and persistent storage

- [Frozen run scope](FINE_TUNING_RUN.md), [complete outcome receipt](evidence/modal/ft-from-P-seed7-20261019-v1/fine_tuning/summary.json), [CPU pretrained-loading/gradient check](evidence/modal/ft-checks-20261019-v1/fine_tuning_validation/real_data_smoke.json).
- [Fixed final-epoch diagnostic](evidence/modal/ft-final-epoch20-20261019-v1/final_epoch_diagnostic/summary.json).
- [Original exact-start outcome](evidence/modal/ft-from-P-seed7-20261019-v1/fine_tuning/Original/evaluation_outcome.json), [ordinary fine-tuning](evidence/modal/ft-from-P-seed7-20261019-v1/fine_tuning/A/evaluation_outcome.json), [extra supervision](evidence/modal/ft-from-P-seed7-20261019-v1/fine_tuning/B-oracle/evaluation_outcome.json).
- The run directory preserves source, model-config, checkpoint, action-scaling, sample-trace, native-command and video hashes.
- Source checkpoint SHA-256: `f6656e2cddeaf3879bad42fffff585238f1896347b8a46ba0d4f76627ac4c7e0`. Its bytes are unchanged after the run.
- Fine-tuned checkpoint SHA-256: ordinary `35d71e4d388d208dbe24b972ef74f2be8473b670d01f5d7830d985528695fce2`; extra supervision `ec56a95cd26c1d6f03cabf04bea170737939004cb422442e990dc90b90b16962`.
- Fixed final-epoch checkpoint SHA-256: ordinary `4473679307be436c6984626cf737b08ad0b645eb0035964335d6724246cec79b`; extra supervision `55ae5867151d185148afe7e6f1f9bdbad26b55ab8df64a3c039e8cb7f7ffdf16`.
- Modal Volume `lewam-rich-supervision-storage`, evidence `/results/rich_supervision/modal/ft-from-P-seed7-20261019-v1/fine_tuning/`; checkpoints and native video directories are recorded in each outcome.
- Persistent viewer `/artifacts/fine_tuning_inference/ft-from-P-seed7-20261019-v1/`; local `/home/hero/lewam_richer/artifacts/fine_tuning_inference`. Serve with `python -m http.server 4175 --bind 127.0.0.1 --directory /home/hero/lewam_richer/artifacts/fine_tuning_inference`.

Human-gold annotation, teacher supervision, unseen-demonstration evaluation and the final four-arm study remain separate work.
