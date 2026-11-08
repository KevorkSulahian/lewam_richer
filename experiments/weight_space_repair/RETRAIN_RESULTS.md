# New FIT-rich LeWAM training complete — 2026-11-08

**Completed and independently verified:** one new rich checkpoint, five complete
passes, 1,665 updates, 588.06 seconds local GPU time, $0 paid spend. This is not
recovery of Paper 1's missing D_s7_w5 checkpoint, and no task-success claim follows.

![Training objectives by complete pass](retrain_results/training.png)

| Source | Unique FIT starts | Presentations | Coverage per start |
|---|---:|---:|---:|
| Ordinary | 10,640 | 53,200 | exactly 5 |
| Jointly successful corrections | 6,265 | 31,325 | exactly 5 |

The cache supplies 72 ordinary FIT episodes and 76 joint correction traces across
57 episodes. Thirty-seven progress-only cached traces were excluded after the
initial data-audit error, before any optimizer update. V1's zero-update failure
is preserved; V2 did not relax the joint-success criterion. All 131 original joint
raw traces survive locally, but held-out development/audit episodes were not used.

The independent audit recomputed row coverage from the update ledger, compared
native and optimizer checkpoints, verified finite values and source BN buffers,
and checked the archived implementation against its pre-run hashes. The original source checkpoint
and action normalization were preserved. Encoder affine/backbone and
transformer weights changed under full native adaptation; running BN statistics
remain exact. Teacher gradients were absent and preservation was zero at source.

New model identity: **New FIT-rich LeWAM s7 pass5**.
SHA-256: `8c48940543f57b38673aefd4a44feb296483ddb8a8c0744c91f425f6fa99d7ad`.
Raw checkpoint: `artifacts/research_v2/weight_space_repair_retrain_20261108_v2/lewam_pass5.pt`.
Full optimizer, RNG, coverage and source snapshots remain alongside it outside Git.

[Completion](retrain_results/completion.json) · [Independent verification](retrain_results/verification.json)
· [Per-pass mean minibatch objectives](retrain_results/history.json)
· [Training scope and recipe differences](RETRAIN_RUN.md).

The recipe differs from historical Paper 1 training: FIT rather than full TRAIN,
center crops, complete source passes and separate native/SIGReg microbatch losses.
Its historical score is unknown. There is one continuation seed and no independent
method replication. No endpoint was selected from rollout outcomes.

The next matched rich-only replay is pinned by
`NEW_RICH_DISCOVERY_20261108_CONTRACT.json`. It reuses the completed 16 original
trajectories and starts/noise; no original rollout repeats. The new checkpoint
is admitted by its explicit training receipt and lineage, not by weakening the
missing historical-checkpoint guard. Live LLM calls remain unlaunched.

Validation: 46 tests passed plus native zero-update preflight, actual GPU fit,
strict final reload and independent saved-weight/coverage audit. Paper 1 unchanged.
