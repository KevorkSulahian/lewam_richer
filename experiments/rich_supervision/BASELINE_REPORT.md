# Full P baseline results

Vanilla LeWAM TC achieved **78% native task success (39/50 episodes)** on Tool Hang, with training seed 42 and evaluation seed 42.

The seed-42 TC baseline completed **120 epochs / 160,320 expected optimizer updates**
in **12.28 hours**. The upstream model, loss code,
batch size 64, fp32 precision, ten-epoch warmup, and 120-epoch schedule were kept.
Mmap/four workers/prefetch two and local-to-Volume atomic checkpoint sync are
resource adaptations. Full training was performed once.

![Full training and validation curves](figures/baseline_p_learning_curves.png)

| Training measure | Observed value |
|---|---:|
| Best validation action loss | 0.28403 at epoch 113 |
| Final validation action loss | 0.28935 |
| Final validation state-latent std | 0.97413 |
| Best checkpoint size | 63,625,015 bytes |
| Final completed epoch | 120 |

The upstream best-checkpoint rule is minimum validation action loss. This P
protocol splits sample starts and fits action statistics over the released
dataset; it is not an episode-held-out or training-only-statistics Q experiment.
Latent MSE and SIGReg are internal objectives, not comparable physical dynamics
metrics. One training fit and one evaluation seed do not establish replication
across training seeds, generalization, or a rich-supervision improvement.

## Native control evaluation

The recovered native TC evaluation completed **50 episodes**, with
**39/50 successes (78.0%)**, evaluation seed 42.

![Native Tool Hang task outcomes](figures/baseline_p_control_success.png)

The original L4/32 GiB worker was killed during 50-environment evaluation
(SIGKILL/137; probable host-memory exhaustion). The recovery used L40S / 96 GiB
host RAM / eight CPU cores. It kept the native 50-environment invocation,
checkpoint, seed, task-only success check, initialization draw, and per-episode
budgets unchanged. No training was repeated. Incomplete output from the first
attempt was archived on the Volume before recovery. Different GPU hardware can
produce floating-point variation; the evaluation resource adaptation is explicit.


The successful evaluation command took **14.08 minutes** including its initialization and video output.

## Inspectable evidence

- [Complete training log](evidence/modal/seed42-20261019-v1/post_training_snapshot/baseline/tc_training.log) and
  [command receipt](evidence/modal/seed42-20261019-v1/post_training_snapshot/baseline/tc_training_command.json).
- [All epoch metrics as CSV](evidence/modal/seed42-20261019-v1/training_curve.csv) and
  [training results JSON](evidence/modal/seed42-20261019-v1/training_results.json).
- [Checkpoint hashes](evidence/modal/seed42-20261019-v1/post_training_snapshot/baseline/checkpoint_manifest.json); best SHA-256:
  `f6656e2cddeaf3879bad42fffff585238f1896347b8a46ba0d4f76627ac4c7e0`.
- [Original worker failure](evidence/modal/seed42-20261019-v1/container_failure.log).

Checkpoints remain on `lewam-rich-supervision-storage` under
`/checkpoints/p_tc_seed42-20261019-v1/`; results/videos are under
`/eval/lewam_policy/p_tc_seed42-20261019-v1/`. Dataset/installed simulator version
and legacy dependency findings remain documented in [BOOTSTRAP_REPORT.md](BOOTSTRAP_REPORT.md).

The next research work is Q split/index/crop/annotation plumbing and the grounding
pilot after evaluating baseline quality. No Q arms, teacher cache jobs, or final
four-arm study have been launched.

[Recovered evaluation outcome](evidence/modal/seed42-20261019-eval-v2/baseline_eval/outcome.json) · [Complete evaluation log](evidence/modal/seed42-20261019-eval-v2/baseline_eval/tc_evaluation.log).
