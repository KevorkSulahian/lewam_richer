# Rich-supervision experiment workspace

**Research v2:** [implementation, roadmap and evidence ledger](research_v2/README.md).
Step 1 is the frozen negative-result paper. The next program studies perception,
embedding, information quality, capacity and sensor fusion within LeWAM. Local
software is prepared; new scientific measurements and paid execution are pending.

**Current handoff, 2026-10-27:** [final research closeout](RESEARCH_CLOSEOUT.md).
The completed RSS study did not improve over frozen (82% frozen, 80% ordinary,
75% primary correction method). The [revised manuscript](../../docs/rss2027/paper.pdf)
is ready for author review with its limitations. The mechanism follow-up is
closed incomplete, with its gate unmeasured; the original Tool Hang plan is
deferred and incomplete. **Paid compute remains on hold.**

## Historical milestone notes

The following entries preserve prior milestones. Their running/pending wording
and proposals do not override the current closeout or authorize another run.

**Current implementation audit:** the original Tool Hang A/B/C/D plan is incomplete. See [learning curves, next experiments and scope audit](PROGRESS_AND_NEXT_STEPS.md) and [master implementation status](IMPLEMENTATION_STATUS.md). No new ML run was launched for this audit.

**Latest Square outcome:** complete_first_training_pair. See [visual report](SQUARE_REPORT.md) and [final status](SQUARE_STATUS.md). No further ML work is queued in this first pair.

**Completed Square specialist study:** both fresh-seed42 arms completed 120 full
passes and all 320 declared rollouts. Vanilla TEST scored 43/50 and 39/50;
relative-location scored 36/50 and 36/50. See the [report](SQUARE_REPORT.md),
[status](SQUARE_STATUS.md) and [original contract](SQUARE_RUN.md).

**Completed preservation / broader-recovery / replica study:** all eight fits and
480 new native evaluation rollouts finished. Every fit completed ten full dataset
passes. Increasing preservation weight from 1 to 5 on the original data brought
recovery + location to **21/30 and 23/30**, matching frozen P's scores.

The expanded source passed its fixed gate: 55 verified recovery traces across
36 TRAIN demonstrations, with 15,539 recovery actions. Each expanded fit saw all
72,268 eligible action starts exactly ten times, across 11,300 updates.

| Training seed | Expanded recovery only | Expanded recovery + location |
|---|---:|---:|
| 0 | 20/30 · 20/30 | 15/30 · 20/30 |
| 1 | 22/30 · 21/30 | 18/30 · 20/30 |
| 7 | 17/30 · 24/30 | 24/30 · 19/30 |

Each pair lists action-noise seeds 70007 and 170007. Frozen P scores **21/30 ·
23/30** on the same 30 familiar starts. **Broader recovery data and location
supervision did not establish a consistent gain over frozen.** These starts were
in P's pretraining pool; repeated noise/training seeds are not new demonstrations.
No checkpoint was promoted, and no further ML work is queued.

See the [visual report](PRESERVATION_EXPANSION_REPORT.md),
[all 660 evaluation recordings](http://127.0.0.1:4187/),
[all 160 new TRAIN source attempts](http://127.0.0.1:4187/sources/),
[completion status](PRESERVATION_EXPANSION_STATUS.md),
[fixed contract](PRESERVATION_EXPANSION_RUN.md), and
[artifact/shutdown verification](evidence/modal/preserve-expand-20261021-v1/artifact_verification.json).
Old pilots remain complete. Sealed TEST and the final four-arm study remain untouched.

**Completed matched recovery-learning pilot:** frozen: 21/30 and 23/30; ordinary: 25/30 and 16/30; recovery: 20/30 and 23/30 at the two declared action-noise seeds.
Both copies started from P and received 1,280 equal updates. The recovery source
passed on five TRAIN demos (seven traces, 1,894 post-disturbance actions).
All 180 native inference recordings and 32 source attempts are retained; one fit
seed, thirty familiar validation starts reused twice, original P pretraining overlap.
Keep frozen P as the reference pending independent replicas. See the
[visual comparison](SELF_RECOVERY_FIT_REPORT.md), [all 180 recordings](http://127.0.0.1:4185/),
[source report](SELF_RECOVERY_REPORT.md) and [completion status](SELF_RECOVERY_STATUS.md).
No sealed test or final four-arm study; no ML work remains queued in this run.

**Completed recovery diagnosis and expert feasibility:** the failure audit passes
all sixty starting-image and native-outcome checks. Of sixteen failed frozen
recordings, nine never insert the frame, six fail to hang the tool, and one never
grasps it. These are thirty familiar starts reused at two noise seeds.

All **64 expert attempts** completed on eight training demonstrations. Initial
hand-path tracking qualifies on **2/8**, versus a required four. The corrected
object expert completes **4/8 disturbed attempts**, but only **1/8** also has a
successful matched control and meets the full quality gate. The intermediate
object version and its release-order bug are preserved. **No recovery-data
collection, new fine-tuning or new learned-policy evaluation was launched.**
The recovery-learning hypothesis remains untested; the automated expert is the
current missing capability. No further ML job is queued, and frozen P is unchanged.

See the [visual recovery report](RECOVERY_REPORT.md),
[all 64 recorded expert attempts](http://127.0.0.1:4183/),
[bounded scope and repairs](RECOVERY_RUN.md), and
[artifact/shutdown receipt](evidence/modal/recovery-20261021-v1/recovery/artifact_verification.json).
The exact 469-action replay and native Euler contact-cache proof repaired the
offline audit without changing live scoring or thresholds. All raw traces, videos
and failed checks are retained on the LeWAM Modal Volume. Resource proxy: **$0.732**,
not an invoice; build/startup/storage/egress excluded. The test split remains
untouched, and RLM resources are unchanged.

**Completed coverage/duration study:** all three requested steps are complete. The
label audit repaired a sampling cutoff that missed 97.0% of eligible sustained-success
positives. The new selection retains 280 hanging and 233 sustained-success positives
across 118/115 training demonstrations. Two controlled frozen repeats scored 21/30
with exact full trace/noise/video equality on distinct GPUs.

| Checkpoint | Noise seed 70007 | Noise seed 170007 |
|---|---:|---:|
| Frozen P | 21/30 | 23/30 |
| Fixed epoch 5 | 20/30 | 19/30 |
| Fixed epoch 10 | 22/30 | 21/30 |
| Fixed epoch 20 (primary) | 15/30 | 23/30 |

**No consistent improvement over frozen; keep frozen as the reference.** Longer
training changed success by −5/+4 tasks versus epoch 5, and −6/0 versus frozen.
One continuous P-initialized fine-tune produced all three snapshots; all 5,120
update records, source/config identities and checkpoint bytes were checked.
An epoch here is 256 minibatches, not a full dataset pass. The action decoder
remained frozen, so this does not exhaust full-policy training options.

See the [complete visual report](COVERAGE_DURATION_REPORT.md),
[all 240 unique inference recordings](http://127.0.0.1:4181/),
[fixed scope](COVERAGE_DURATION_RUN.md), and
[artifact verification receipt](evidence/modal/coverage-duration-20261020-v1/coverage_duration/artifact_verification.json).
All 270 declared rollouts completed, including one duplicate frozen repeat.
The controlled protocol uses thirty familiar starts at two flow-noise seeds,
not sixty independent demonstrations; the original P model saw this pool.
Historical native scores remain separate and their variation remains unexplained.
All three study apps stopped; no further fit or evaluation is queued. The sealed
test and final four-arm study remain untouched. Resource proxy: $6.099, not an
invoice; build/startup/storage/egress excluded. Raw data, checkpoint hashes and
recordings persist on the separate project Modal Volume; RLM resources are unchanged.

**Previous completed three-improvement pilot:** all three routes were implemented and evaluated on the same twenty familiar starts. Fresh frozen scored **13/20** (retained frozen replay **16/20**); previous supervised **16/20**; blends 25/50/75% **16/14/15**; new recipe control **15/20**, action-preserving **15/20**, task-supervised **12/20**. **No robust improvement over frozen was established.** All three P-initialized fits and all **160 native rollouts** completed; no checkpoint was promoted.

See the [complete visual report](IMPROVEMENT_STUDY_REPORT.md), [all 160 inference recordings](http://127.0.0.1:4179/), [fixed scope and recorded repair](IMPROVEMENT_STUDY_RUN.md), and [final source/gradient/artifact readback](evidence/modal/improve-three-20261020-v1/improvements/artifact_verification_all.json). The [blend-only report](BLEND_RESULTS.md) remains preserved. All three milestone apps stopped; the fifty-start test and final four-arm study remain untouched.

Action anchoring reduced full-decoder drift by **30.0%** without increasing completion versus its matched control. Task/anchored relative-translation errors both round to **1.26 cm**; extra task supervision did not demonstrate a task gain. The initial label gate stopped before fitting: only one training row had persistent-success labels. A CPU-only repair reused the exact label bytes and masked that target in every arm; fifteen geometry and four binary targets remained, with only ten hanging positives. Source/cache/model hashes and both failed/repaired evidence are preserved. Resource proxy **$3.715**, not an invoice; build/startup/storage/egress excluded. RLM resources/ledgers were untouched.

The source P model already saw the demonstration pool. Initial images/states and recorded settings match across candidates, but retained frozen 13/20 versus 16/20 variation remains unresolved; tiny post-step differences precede image/action divergence. Keep frozen as the reference. Investigate evaluation repeatability and late hanging/release-label coverage before larger fitting; no further run is queued.

**Previous completed matched evaluation:** the fixed final epoch-5 checkpoints score **frozen 16/20, ordinary 11/20, supervised staged 16/20** on the verified setup. Supervised rescues three frozen failures and loses three frozen successes; no net task gain. Assembly is reached on 18/20 supervised starts versus 16/20 frozen. All 400 captured initial fields match each candidate to frozen; primary runtime/backend settings match. The retained ordinary thread-8 context and declared thread-4 control have identical executed actions/states over 1,360 global steps. Historical frozen 13/20 and supervised 12/20 remain unexplained and preserved. No new training or sealed-test evaluation. All four milestone apps stopped.

See the [visual matched report](MATCHED_EVALUATION_REPORT.md), [all sixty primary inference recordings](http://127.0.0.1:4178/), [declared scope and repairs](MATCHED_EVALUATION_RUN.md), and [persistent integrity checks](evidence/modal/matched-evaluation-20261020-v1/matched_evaluation/artifact_verification.json). There were 60 new rollouts (40 primary and 20 in the retained thread-8 context), on twenty unique familiar starts; the frozen reference is reused, not pooled as another sample. The source already saw the demonstration pool. Offline timeout/cancellation and settings-control evidence are retained. Compute proxy is about $1.51 including repairs, not an invoice.

The subsequent improvement proposal was authorized in `IMPROVEMENT_STUDY_RUN.md`; its completed results are recorded above.

**Previous completed full replay diagnostic:** two full unchanged-policy replays on distinct physical L40S GPUs both scored **16/20**. Their complete numeric traces and per-replan hash streams were byte-identical over 1,080 recorded global steps; every native video in both runs matched the earlier 16/20 reference byte for byte. The historical 13/20 run remains preserved and unexplained. No new training or sealed-test evaluation occurred. The app ended. See the [visual full-replay report](FULL_REPLAY_REPORT.md) and [all forty inference recordings](http://127.0.0.1:4177/).

- [Full replay integrity, browser and persistent readback checks](evidence/modal/full-replay-20261020-v1/full_replay/artifact_verification.json), [GPU shutdown](evidence/modal/full-replay-20261020-v1/full_replay/shutdown.json), and [~$0.79 requested-function compute proxy](evidence/modal/full-replay-20261020-v1/full_replay/total_compute_estimate.json), not an invoice.

**Previous completed replay diagnostic:** six 32-action prefixes (two repeats per setting) produced identical numeric traces on all twenty familiar starts, under current settings, explicit simulator seeds, and deterministic GPU settings. The 16/20 versus 13/20 historical reference discrepancy is **still unexplained**; no full-task score was rerun or revised and no training occurred. An initial constructor compatibility failure was preserved and repaired before the four unfinished checks. Both apps ended. See the [visual replay report](REPLAY_DIAGNOSTIC_REPORT.md). Next priority: full-trajectory action/state tracing before larger fine-tuning.

- [Persistent replay report/evidence readback](evidence/modal/replay-prefix-20261020-v2/replay_diagnostic/artifact_verification.json), [shutdown check](evidence/modal/replay-prefix-20261020-v2/replay_diagnostic/shutdown.json), and [combined ~$0.44 requested-function compute proxy](evidence/modal/replay-prefix-20261020-v2/replay_diagnostic/total_compute_estimate.json), not an invoice.

**Previous completed experiment:** matched dense supervision and gradual visual unfreezing did not improve task success over the frozen policy: **frozen 13/20, ordinary 11/20, staged 12/20**. All three started from our trained 13-hour checkpoint and the same learned box predictor; each predictor received 40,960 labeled-example presentations. All 1,024 active staged updates passed the 10% auxiliary-gradient cap. These are twenty familiar starts and one training seed, not an unseen-data result. The unchanged reference previously scored 16/20 on the same nominal setup; its replay variation remains unexplained and limits interpretation. The Modal app stopped; the fifty test episodes remain unevaluated. See the [visual report](STAGED_FINE_TUNING_REPORT.md) and [all sixty inference recordings](http://127.0.0.1:4176/). Evaluation repeatability is the next priority before larger training.

- [Final integrity and gradient checks](evidence/modal/staged-dense-seed 7-20261020-v1/milestone_validation.json)
- [Desktop/mobile playback checks](evidence/modal/staged-dense-seed 7-20261020-v1/browser_validation.json) and [persistent artifact readback](evidence/modal/staged-dense-seed 7-20261020-v1/artifact_verification.json)
- [No active project GPU](evidence/modal/staged-dense-seed 7-20261020-v1/shutdown.json) and [approximately $1.13 requested-compute proxy](evidence/modal/staged-dense-seed 7-20261020-v1/staged_comparison/compute_estimate.json), not an invoice

**Previous completed diagnostics:** the old box-predictor learning rate limited learning. With the policy frozen, validation box IoU improved from **0.120 to 0.711** across 299 labels. In matched short joint fits, changing only the head rate improved all-label IoU from **0.069 to 0.593**. Action prediction did not improve over the original model, and no new robot-success evaluation was run. The faster head also produced larger auxiliary gradients; a better box predictor is not yet a better robot policy. Both diagnostic apps stopped. See the [visual diagnostic report](GROUNDING_DIAGNOSTIC_REPORT.md).

- [Diagnostic integrity checks and canonical Torch tests](evidence/modal/grounding-check-20261020-v1/grounding_diagnostics/milestone_validation.json)
- [Thirty-file persistent report/figure/receipt readback](evidence/modal/grounding-check-20261020-v1/grounding_diagnostics/artifact_verification.json)
- [Both apps stopped](evidence/modal/grounding-check-20261020-v1/grounding_diagnostics/shutdown.json), [approximately $0.57 requested-compute proxy](evidence/modal/grounding-check-20261020-v1/grounding_diagnostics/total_compute_estimate.json) (not an invoice)

**Previous completed experiment:** we fine-tuned two copies of our trained checkpoint for 5,120 updates each. The unchanged model scored **16/20**. Action-loss-selected epoch-1 checkpoints scored **17/20 ordinary** versus **15/20 extra tool supervision**. Fixed final epoch-20 checkpoints scored **16/20 ordinary** versus **14/20 extra supervision**. Extra supervision did not improve task success in this experiment. All twenty starts were in the source model's pretraining pool; this is not an unseen-data generalization test. Both GPU workers stopped.

- [Fine-tuning charts and actual inference](FINE_TUNING_REPORT.md)
- [Integrity and source-weight validation](evidence/modal/ft-from-P-seed 7-20261019-v1/milestone_validation.json)
- [Selected-view browser checks](evidence/modal/ft-from-P-seed 7-20261019-v1/browser_validation_selected.json), [final-view checks](evidence/modal/ft-from-P-seed 7-20261019-v1/browser_validation_final.json), and [112-file persistent readback](evidence/modal/ft-from-P-seed 7-20261019-v1/artifact_verification.json)
- [Requested-compute estimate](evidence/modal/ft-from-P-seed 7-20261019-v1/compute_estimate.json) (measured app windows, not an invoice)
- [All 100 inference recordings: selected and final-checkpoint views](http://127.0.0.1:4175/)
- [Primary fine-tuning evidence](evidence/modal/ft-from-P-seed 7-20261019-v1/fine_tuning/summary.json)
- [Fixed final-epoch diagnostic](evidence/modal/ft-final-epoch20-20261019-v1/final_epoch_diagnostic/summary.json)

The previous three authorized next steps are complete: the P checkpoint comparison across three evaluation seeds,
the frozen Q held-out pipeline, and a matched seed-7 A/B-oracle short pilot.

| Experiment | Training and models | Evaluation | Measured result |
|---|---|---|---|
| P reference | Released TC checkpoint vs our full 120-epoch vanilla fit | Shared released pool; 50 starts × evaluation seeds 42/0/1 | Released 55.3 ± 10.1%; ours 78.0 ± 2.0% (sample SD) |
| Q pilot | Fresh identical initialization; vanilla A vs simulator tool-box B-oracle; 1,280 updates each | Same 20 validation starts; seed 70007 | Both 0/20 task success; best val action losses 0.5695 / 0.5724 |
| Q sealed test | 50 whole episodes | Not evaluated | Pending final study lock |

The Q pilot verifies the supervised training/inference path. It does not demonstrate a task-success gain.
Its budget is about 0.8% of the full P fit's update count; P and Q also use different data partitions.
B-oracle's final validation box IoU is 0.356 on 32 retained labeled targets in the fixed validation subset.
Human-reviewed core B, teacher inference, full-length Q training and the final four-arm study remain pending.
Both GPU workers stopped; artifacts persist on the project Modal Volume.

- [Current paired fine-tuning scope](FINE_TUNING_RUN.md)
- [Current implementation status](IMPLEMENTATION_STATUS.md)
- [Bootstrap results and limitations](BOOTSTRAP_REPORT.md)
- [Visual throughput report and measured baseline budget](THROUGHPUT_REPORT.md)
- [Full baseline learning curves and results](BASELINE_REPORT.md)
- [Released TC checkpoint comparison and inference videos](INFERENCE_COMPARISON.md)
- [Completed three-seed reference comparison](THREE_SEED_REFERENCE.md)
- [Q pilot learning curves and paired inference](Q_PILOT_REPORT.md)
- [Inference browser checks](evidence/modal/q-pilot-seed 7-20261019-v1/browser_validation.json) and [47-file persistent readback](evidence/modal/q-pilot-seed 7-20261019-v1/artifact_verification.json)
- [Requested-compute estimate from measured run windows](evidence/modal/next_stage_compute_estimate.json) (estimate, not invoice)
- [Held-out Q pipeline and validated simulator tool targets](Q_PIPELINE_REPORT.md)
- [Current three-seed reference and bounded pilot scope](NEXT_STAGE_EXECUTION.md)
- [Completed baseline run](BASELINE_RUN.md)
- [Full baseline manifest](baseline_P_manifest.json)
- [Modal commands and resource limits](MODAL_RUNTIME.md)
- [Full implementation plan](IMPLEMENTATION_PLAN.md)

## Local audit and helper checks

From `/home/hero/lewam_richer/lewam`:

```bash
.venv/bin/python -m pytest tests/rich_supervision -q
.venv/bin/python scripts/rich/audit.py --help
.venv/bin/python scripts/rich/inspect_data.py --help
```

The local `.venv` is an isolated audit/test environment. It does not contain
the GPU/simulator stack; the canonical runtime runs on Modal. The historical
local audit therefore reports incomplete runtime readiness. Its receipts are
separate from the completed real-data Modal prepare/smoke results.

The HDF5 inspector reads source bytes, every action row, episode boundaries,
and first/last images per episode/view. It does not claim to decode all frames;
the completed remote upstream decompressor performed that separate check.

```bash
.venv/bin/python scripts/rich/inspect_data.py \
  --dataset /path/to/toolhang.h5 \
  --output /path/to/toolhang_inspection.json \
  --expected-sha256 98a2578938aae6175a1ab1d28ce308bee45ecda1d662f4109998dfe6e04fca0b
```

Compressed images require `hdf5plugin`, installed in the Modal runtime.

## Provenance and remaining work

The full native checkout is pinned to `f57659f`; original tracked files remain
unchanged. Rich additions are optional helper modules and launch scripts.
Source history and the earlier import snapshot are documented in
[upstream_audit.md](upstream_audit.md).

`protocol.json` records the verified dataset revision/hash and completed
bootstrap. The Q split, training-only statistics, crop plumbing and simulator tool-box cache are frozen and validated.
The seed-7 A/B-oracle training and inference path is implemented; the matched seed-7 A/B-oracle pilot completed with 0/20 task successes in both arms.
See the report for learning curves, exact budget, hashes and limitations. Teacher configuration availability does not establish
successful image inference. Human-reviewed labels, teacher diagnostics, full-length Q training
and the final four-arm study remain pending.

Synthetic test receipts are marked explicitly and never count as real-data or
rollout evidence. The completed Modal receipts use real benchmark data.
