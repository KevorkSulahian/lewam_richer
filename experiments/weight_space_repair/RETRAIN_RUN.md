# New rich continuation — 2026-11-08

**V2 is the current contract.** V1 stopped in the data audit before output
creation or optimizer updates: the 113 cached progress successes include 37
progress-only cases. V2 retains the joint-success criterion, selecting 76 joint
FIT corrections across 57 episodes (6,265 starts), with the same 10,640 ordinary
starts and 1,665 updates. Historical native qualification receipts and raw trace
hashes verify membership. No failed model update or evaluation was repeated.
Use `RETRAIN_20261108_V2_CONTRACT.json` and output suffix `_v2`. The original V1
contract and zero-update failure receipt remain preserved. Counts below describe
the initial V1 proposal and are superseded by this correction.

The user explicitly authorized checking Modal again and starting training if the
old checkpoint was unavailable. Both Volume-name and historical-ID readbacks again
returned NotFoundError. Their receipt is outside Git at
`artifacts/research_v2/weight_space_repair_rich_inputs/modal_recheck_20261108.json`.

This is a **new checkpoint**, not recovery of Paper 1's D_s7_w5/pass5 weights.
All 131 original jointly successful progress traces survived locally and match
their historical hashes. The original prepared full-TRAIN package is absent.
This run deliberately uses the already verified FIT cache and preserves later
FIT/development/audit boundaries: 72 ordinary FIT episodes, 10,640 eligible
ordinary starts; 113 jointly successful FIT correction traces across 68 episodes,
7,791 eligible corrective starts. Learner-prefix actions are excluded as targets.

The fixed `RETRAIN_20261108_CONTRACT.json` specifies:

- Original Square source and its action normalization; full native weights train.
- Source BN running buffers fixed; affine parameters trainable.
- Seed 7, **five complete passes of every row in both sources**, batch 32, 1,665
  updates total. No discarded tail batches or outcome-based endpoint selection.
- Native action/world/SIGReg objectives for each source; corrective microbatches
  spread over ordinary updates. Deterministic ordinary action-flow preservation
  against the original teacher, coefficient 5. The teacher gets no gradients.
- AdamW learning rate 1e-5, decay 1e-4, gradient clipping 1, two-pass linear
  warmup, then constant; fp32. No architecture/normalization change.
- Local GPU only, $0 paid spend, one-hour training cap including profile/checkpoint
  work, zero live LLM calls. Source/cache/split hashes verified before training.
- Four zero-update preflight backwards (two warmups, two timed), source state
  restored before actual updates. Preservation must be zero at the source, teacher
  gradients absent and BN buffers exact. Profile must fit the declared cap.
- Atomic periodic optimizer/model/coverage/RNG checkpoints and fixed final native
  pass-5 checkpoint. Preserve failures/partial states; no automatic retry.

Compared with Paper 1, this uses FIT 72/113 rather than full TRAIN 120/131,
verified center crops rather than the random crop bank, complete 32-row source
passes rather than 48+16 case-uniform mixed batches, and separate source native
loss/SIGReg terms. These are explicit new recipe choices; no historical score is
assigned to this new model. There is one continuation seed, not a method replication.

From `lewam/`, only when no output for this run exists:

```bash
MUJOCO_GL=egl PYTHONPATH=.:experiments/weight_space_repair \
  ../artifacts/research_v2/native_runtime/bin/python -u \
  -m weight_space_repair.retrain --execute-local \
  --contract experiments/weight_space_repair/RETRAIN_20261108_V2_CONTRACT.json
```

Output: `artifacts/research_v2/weight_space_repair_retrain_20261108_v1/` outside
Git. Inspect intent/preflight/status/latest/completion/failure before any continuation.
Do not overwrite the original source, completed fits or historical RSS receipts.

After completion, verify coverage, BN buffers, teacher state, strict native reload,
source immutability and the final checkpoint hash. Rich replay and LLM evidence
must then use an explicitly new model identity and new hash-pinned contracts;
the missing historical checkpoint guard must never be silently bypassed.
Original discovery recordings can be reused; no original rollout needs repetition.
Live LLM execution remains outside this training contract.

Validation before launch: 44 tests passed, including deterministic full-source
coverage and source-zero preservation with absent teacher gradients. Synthetic
checks do not establish learning, native GPU fitting or manipulation success.
