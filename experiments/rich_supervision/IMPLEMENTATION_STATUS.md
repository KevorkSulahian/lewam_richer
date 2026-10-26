# Implementation status

## Research closeout — 2026-10-27

Read the [final research closeout](RESEARCH_CLOSEOUT.md) for the current decision
and evidence map. The RSS Square correction study completed all 20 fits and
3,400 rollouts; its primary improvement target was not met (frozen 82%, ordinary
80%, primary D 75%). State/flexibility checks completed without a demonstrated
held-out benefit. The subsequent mechanism diagnostic is **closed incomplete**;
its readout/gradient/physical-stage questions remain **unmeasured**.

The original Tool Hang plan below remains **incomplete and deferred**. RSS uses
a different A/B/C/D definition and does not close the original study. The current
cycle is closed for evidence-backed reporting; paid compute is on hold. The
revised manuscript is for author review, not an uploaded submission. Earlier
priorities, pending/active notes and reservations authorize no new execution.

## Current scope audit — 2026-10-23

**The original implementation/research plan is not complete.** See the
[source-backed progress audit and recommendations](PROGRESS_AND_NEXT_STEPS.md).
The canonical809-line [implementation plan](IMPLEMENTATION_PLAN.md) is unchanged
and matches the workspace copy. Historical milestone notes below are preserved;
some describe an earlier state that later studies superseded.

| Original plan component | Current state |
|---|---|
| G0 pinned environment, simulator, immutable data/source | Completed on the separate LeWAM Modal runtime |
| G1 original P baseline and reference evaluations | Completed; evaluation seeds are not independent training replicas |
| G2 split/statistics/crops/allowlists | Engineering implemented and validated; human-gold quality gate pending |
| G3 grounding/RNG/checkpoint/pilot infrastructure | Implemented for oracle/engineering pilots; core human-reviewed B remains unfinished |
| G4 semantic image teacher, aligned cache, C/D pilots | 96-image technical inference/cache smoke passed; semantic quality, full cache, native student head and C/D pilots pending |
| G5 full Tool Hang A/B/C/D × seeds42/0/1 | Not run; later P-initialized recovery replicas and Square fits do not substitute |
| G5 matched final-latent and future-state physical probes | Partial supporting diagnostics only; full common-space suite pending |
| G6 artifact-backed reporting | Completed for executed milestones; original complete four-arm FINAL_REPORT remains pending |

Latest additional studies: the [Tool Hang preservation/expansion study](PRESERVATION_EXPANSION_REPORT.md)
completed eight bounded fits and480 new rollouts without consistent superiority.
The separate [Square study](SQUARE_REPORT.md) completed two fresh120-full-pass fits
and320 rollouts; vanilla TEST43/50 and39/50, location36/50 and36/50. The
[early-checkpoint validation](SQUARE_EARLY_REPORT.md) completed120 new pass30
rollouts against reused pass120 references: vanilla14/17 versus24/24 out30,
location12/12 versus21/23. Earlier stopping did not improve task completion.
All these jobs have ended; exact shutdown/archive/readback receipts are retained.
No additional ML job is launched by this scope audit.

The Square action losses are nearly flat late in training, while the learning rate
has decayed to2.04e-8. Lower offline validation loss at pass30 did not imply better
control. The original plan's default best-validation-action checkpoint rule needs
an explicit prospective revision before any final study; original run locks and
results are unchanged. For current score recommendations and remaining acceptance
work, use the new audit rather than interpreting old milestone summaries as a
completed original A/B/C/D experiment. Tool Hang Q TEST remains sealed; Square's
original TEST outcomes have already been viewed and are not a new selection set.

## Historical milestone record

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

**Previous completed replay diagnostic:** six 32-action prefixes (two repeats per setting) produced identical numeric traces on all twenty familiar starts, under current settings, explicit simulator seeds, and deterministic GPU settings. The 16/20 versus 13/20 historical reference discrepancy is **still unexplained**; no full-task score was rerun or revised and no training occurred. An initial constructor compatibility failure was preserved and repaired before the four unfinished checks. Both apps ended. See the [visual replay report](REPLAY_DIAGNOSTIC_REPORT.md). Next priority: full-trajectory action/state tracing before larger fine-tuning.

**Previous completed experiment:** matched dense supervision and gradual visual unfreezing did not improve task success over the frozen policy: **frozen 13/20, ordinary 11/20, staged 12/20**. All three started from our trained 13-hour checkpoint and the same learned box predictor; each predictor received 40,960 labeled-example presentations. All 1,024 active staged updates passed the 10% auxiliary-gradient cap. These are twenty familiar starts and one training seed, not an unseen-data result. The unchanged reference previously scored 16/20 on the same nominal setup; its replay variation remains unexplained and limits interpretation. The Modal app stopped; the fifty test episodes remain unevaluated. See the [visual report](STAGED_FINE_TUNING_REPORT.md) and [all sixty inference recordings](http://127.0.0.1:4176/). Evaluation repeatability is the next priority before larger training.

**Previous completed diagnostics:** the old box-predictor learning rate limited learning. With the policy frozen, validation box IoU improved from **0.120 to 0.711** across 299 labels. In matched short joint fits, changing only the head rate improved all-label IoU from **0.069 to 0.593**. Action prediction did not improve over the original model, and no new robot-success evaluation was run. The faster head also produced larger auxiliary gradients; a better box predictor is not yet a better robot policy. Both diagnostic apps stopped. See the [visual diagnostic report](GROUNDING_DIAGNOSTIC_REPORT.md).

**Previous policy comparison:** two copies of our trained model were fine-tuned for 5,120 updates each. The original scored 16/20. Primary, action-loss-selected epoch-1 policies scored ordinary 17/20 and extra supervision 15/20. The secondary, fixed epoch-20 policies scored ordinary 16/20 and extra supervision 14/20. Extra supervision did not improve task success in this run. Both workers stopped. See [the fine-tuning visual report](FINE_TUNING_REPORT.md); the fifty Q test episodes remain unevaluated.

**Previous milestone:** All three next steps completed; the seed-7 A/B-oracle diagnostic pilot had 0/20 task successes per arm. GPU workers stopped.
**G0 technical readiness:** passed on Modal using real benchmark data.
**G1 baseline reference:** passed for seed 42; **39/50 task successes (78%)**.
**Released author TC checkpoint:** evaluated on the same seed-42 starts; **33/50 (66%)**. See the [paired inference report](INFERENCE_COMPARISON.md).
**Teacher inference:** not run. **B-oracle supervised pilot:** completed with 0/20 task success, matching A's 0/20; no richer-policy gain demonstrated. See [the full visual report](Q_PILOT_REPORT.md).
**P three-seed reference:** ours 78.0 ± 2.0%, released checkpoint 55.3 ± 10.1% (sample SD of evaluation draws). See [the completed report](THREE_SEED_REFERENCE.md).

**Q preparation:** 120/30/50 grouped episode partitions; 56,849 training-only action rows;
four-crop bank; 2,400 training + 300 validation simulator tool boxes; zero test labels.
The [Q pipeline report](Q_PIPELINE_REPORT.md) records the passed alignment and real-data gradient checks.
The core human-annotated B gold gate remains pending; this pilot is separately named B-oracle.

The existing Modal profile works. Run `bootstrap-20261018-v2` completed on
2026-10-18; its app has no running containers. No local GPU is required.
See the [bootstrap report](BOOTSTRAP_REPORT.md) and [visual throughput report](THROUGHPUT_REPORT.md) for evidence and limitations. The [completed baseline run](BASELINE_RUN.md) records the detached job and storage paths.
Earlier terminal DNS/approval failures and the first image-build failure are
historical records, not current blockers.

## Completed implementation

- Full native checkout of upstream `f57659fb26858082975794d37a8f3d380ddc1fa7`
  on branch `rich-supervision-native`. Original upstream model, trainer, and config files remain unchanged.
  The earlier verified source-import branch/tag is preserved.
- Read-only source/runtime auditing, strict atomic JSON receipts, HDF5 schema
  inspection, canonical frame hashes, episode coverage, source IDs, action
  finiteness checks, and explicit synthetic-input handling.
- Separate Modal app, persistent Volume, pinned simulator source revisions,
  CUDA/EGL image, immutable Hub acquisition, decompression, bounded training and
  evaluation, checkpoint hashes, and local evidence retrieval.
- Reused the RLM project's SDK/profile without changing its experiment files,
  volumes, results, or budget ledgers. No credential values were copied.
- Draft protocol and read-only Physical AI reuse inventory.
- Optional trainer profiler with CUDA timing, data-loader wait, checkpoint/commit
  timing, five-second GPU/workload-RAM samples, and exact sampled frame equality.
- Reproducible PNG/SVG research figures, measured budget scenarios, and a completed
  full P baseline manifest. GitHub pushes and visual-report preferences are
  recorded in tracked `AGENTS.md`.

## Actual validation

| Check | Result |
|---|---|
| Local rich-supervision tests | 91 passed; 5 Torch modules skipped locally |
| Coverage/duration canonical checks | 6 audit + 6 noise isolation + 17 training tests passed; no skips |
| Full replay diagnostics | Two sequential containers, five tracing tests each; two 16/20 outcomes, exact complete trace equality on distinct GPUs |
| Replay diagnostic tests and source integrity | 3 passed on Modal; 54 protected upstream files unchanged |
| Staged-comparison pinned Modal Torch tests | 12 passed; all 1,024 active capped-gradient updates independently verified |
| Pinned Modal Q tests | 10 passed, including Torch joins, gradients and optimizer/RNG replay |
| Real-data Q native-model check | Equal disabled-mode losses/gradients; nonzero final-latent auxiliary gradient |
| Upstream data tests on Modal | 9 passed |
| Tool Hang acquisition | 5,030,456,346 bytes; pinned revision and LFS SHA-256 verified |
| Dataset inspection | 200 episodes, 95,962 frames; all action rows finite |
| Scene-camera decompression | All 95,962 frames decoded and NPY hashed |
| CUDA | NVIDIA L4, Torch 2.8.0+cu128; allocation passed |
| Tool Hang simulator | Reset, render, and 20 random steps passed |
| Original TC training path | 16 real updates, finite losses, checkpoints saved |
| Checkpoint reload and TC evaluation | Two real episodes completed; 0/2 success |
| Sustained TC profile | 256 train + 256 validation batches; 224 steady measurements per phase |
| HDF5/decompressed frame equivalence | All episode boundaries + 64 fixed random rows byte-identical |
| RAM and VRAM | CUDA peaks recorded; procfs RAM proxy inconsistent, actual host peak unavailable |
| Full P baseline | 120 epochs in 12.28 h; best val action loss 0.28403 at epoch 113 |
| Full native TC evaluation | 39/50 successes (78%); recovery completed in 14.08 min |
| Released author TC inference | 33/50 (66%) on matched seed-42 starts; identical saved model configuration; 50 additional videos |
| Three-seed P reference | Ours 78.0 ± 2.0%; released 55.3 ± 10.1%, sample SD of three evaluation draws |
| Q matched short fits | Five epochs, 1,280 updates each; equal shared init and all sample/crop traces; strict reload passed |
| Q validation rollouts | 0/20 task successes per arm; all forty actual videos retained; test not evaluated |
| B-oracle grounding | Final validation IoU 0.356 on 32 retained targets; core human-gold gate pending |
| Shutdown | Reference and pilot workers stopped; checkpoint/result artifacts persist |

The two rollouts validate execution only. Sixteen updates do not train a
benchmark policy. The completed full baseline result below is separate from that engineering
smoke. The first full evaluation attempt was killed (137); evaluation-only
recovery on L40S/96 GiB completed the same 50-episode native invocation. `pip check` reports legacy robot dependency conflicts;
these are retained alongside the successful integration checks. Dataset metadata
does not declare a license. See the report for exact reproducibility notes.

## Evidence

Bootstrap run: `evidence/modal/bootstrap-20261018-v2/` contains prepare/smoke
summaries, dataset manifests, runtime freeze, command logs, checkpoint hashes,
evaluation artifacts, preliminary resource forecast, and the executed source
snapshot. `evidence/modal_connection/bootstrap_v2.log` records the cloud launch.

The completed profile is `evidence/modal/profile-20261018-v3/`, with frozen
source, individual batch timings, telemetry, frame equality, checkpoint/commit
timings, and forecast inputs. V1/V2 retain successful throughput measurements
but missing host-memory accounting. V3 captured per-mapping counters, whose
sum failed consistency checks; the report does not use them as physical RAM.
A minimal CPU probe verified the supported
`/proc/PID/smaps` interface before the final run. These earlier runs remain
separate evidence; no missing memory measurement is represented as zero.

Earlier `evidence/phase0/` receipts describe the local audit environment and
source import. Their missing local CUDA/simulator checks do not describe the
completed Modal runtime. The local `.venv` remains an audit/test environment.

## Remaining work after this milestone

The authorized three-step milestone is complete. Full-length Q fits and multiple training seeds
are needed before an efficacy claim. Human-reviewed core B, teacher diagnostics and distillation,
future-latent probes, a dated final study lock and the final four-arm study remain pending.
The pilot's fifty test episodes were not evaluated or used for supervision/selection.

- [Three-seed P reference](THREE_SEED_REFERENCE.md).
- [Q data and oracle alignment](Q_PIPELINE_REPORT.md).
- [Q pilot losses, task outcomes and actual inference](Q_PILOT_REPORT.md).
