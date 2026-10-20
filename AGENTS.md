# Project collaboration preferences

- On 2026-10-21 the user explicitly said "stop to continue later" during the recovery pilot. Work is paused; do not launch or continue any study until the user resumes. Read `experiments/rich_supervision/RECOVERY_STATUS.md` for the exact saved point. The first offline failure audit stopped at a verification assertion; no recovery expert or new training has started.

- The user's 2026-10-21 "ok let's do that" authorizes the new bounded recovery-data pilot in `experiments/rich_supervision/RECOVERY_RUN.md`: diagnose existing controlled failures, verify actual successful training-only recovery actions, then a gated equal-update ordinary-versus-recovery comparison. Do not train on validation/test corrections or unverified expert actions. Keep the completed coverage study unchanged; preserve every expert control and failed attempt. An invalid expert gate stops dependent fitting and must be reported honestly. No sealed test or final four-arm study.

- Commit completed changes and push them to the project's GitHub remote at each completed milestone. Verify the push succeeded and include the commit or repository link in the handoff. Do not force-push or rewrite shared history without explicit authorization.
- Prefer visual reports: use useful charts, diagrams, tables, or representative results alongside concise explanations. Label measured results, estimates, and pending work clearly.
- Preserve evidence and source/checkpoint hashes. Keep credentials, datasets, checkpoints, virtual environments, and bulky generated artifacts out of Git; record their persistent storage locations.
- The existing Modal account is authorized for this project's benchmark/simulator setup and bounded engineering runs. Keep RLM project jobs, files, volumes, and budget ledgers separate.

- On 2026-10-19 the user authorized launching the full P seed-42 baseline and going idle after startup verification. This includes the planned initial 50-episode evaluation; it does not authorize launching the four-arm study.

- Later on 2026-10-19 the user said “ok do it all” for the proposed next steps:
  remaining P evaluations at seeds 0 and 1 for both checkpoints, a frozen Q
  held-out pipeline, and the first matched seed-7 supervised pilot. This covers
  bounded A/B-oracle engineering/pilot runs; it does not launch the final four-arm study.

- The user's later “ok let's do that” authorizes fine-tuning two copies of the
  completed P checkpoint: ordinary continued training versus B-oracle supervision.
  The first bounded run is frozen in `experiments/rich_supervision/FINE_TUNING_RUN.md`.
  Preserve pretrained action units; disclose that the source saw the evaluation pool.

- On 2026-10-20 the user authorized the focused grounding-learning checks and separate-head-rate diagnostic in `experiments/rich_supervision/GROUNDING_DIAGNOSTIC_RUN.md`. These completed with no new simulator rollout or full study. Preserve both the weak original-rate and stronger separate-rate box results, the increased auxiliary-gradient measurements, and the distinction from task success.

- The subsequent “let's do it” authorizes `experiments/rich_supervision/STAGED_FINE_TUNING_RUN.md`: one bounded frozen/ordinary/staged warm-head comparison, matched dense labels, ongoing gradient caps, and sixty native rollouts on twenty shared validation starts. This is separate from the final four-arm study; retain all outcomes and familiar-data limitations.

- The staged warm-head comparison completed: frozen 13/20, ordinary 11/20, staged 12/20; no task gain over frozen. All sixty rollouts and hashes are retained. The identical frozen checkpoint previously scored 16/20 on the same nominal setup; investigate evaluation repeatability before larger training. This bounded run is finished and its app stopped; do not relaunch it as pending work. See `experiments/rich_supervision/STAGED_FINE_TUNING_REPORT.md`.

- The user's “resume now” authorizes the bounded evaluation-repeatability diagnostic in `experiments/rich_supervision/REPLAY_DIAGNOSTIC_RUN.md`: six 32-action prefix checks, no training or full success-rate rerun. Preserve historical scores and distinguish instrumented/seeded diagnostics from the original evaluator.

- Replay-prefix diagnostic completed: V1 retained a pre-action constructor error; V2 repaired base-constructor seed injection and executed only four unfinished prefixes, reusing two V1 native prefixes. All six 32-action traces on twenty familiar starts were identical; the historical 16/20 vs 13/20 cause remains unresolved. Apps ended; no new task-success result or training. See `REPLAY_DIAGNOSTIC_REPORT.md` in the experiment folder. Full-trajectory tracing is pending, not part of the completed prefix job.

- The user's following “ok” authorizes `experiments/rich_supervision/FULL_REPLAY_RUN.md`: two sequential single-use full-trajectory frozen-policy trace calls, on the existing twenty familiar starts. Preserve both new diagnostic outcome vectors and all historical scores. No training, sealed-test evaluation or four-arm study.

- Full replay diagnostic completed: two unchanged-policy runs on distinct physical GPUs both 16/20, 1,080 global steps, exact numeric/replan trace equality; all forty videos reproduce the earlier 16/20 recordings byte for byte. Historical 13/20 remains unresolved and retained. No training/test study; the two calls ended. See `experiments/rich_supervision/FULL_REPLAY_REPORT.md`; do not relaunch this completed diagnostic as pending work.

- The following “ok” authorizes `experiments/rich_supervision/MATCHED_EVALUATION_RUN.md`: two new full native evaluations of the completed ordinary/staged final checkpoints against the existing verified frozen reference, plus retrospective task-stage and visual failure analysis. No new training, sealed-test work or four-arm study.

- Matched-evaluation setup audit: original ordinary invocation used 8 Torch inter-op threads versus 4 in frozen/staged. Its valid 11/20 result is retained separately. A documented single ordinary-only control pins 4 before model initialization, with fresh paths and a predeclared primary role regardless of score; it repairs the matched-settings requirement within the existing compute reservation. Preserve interrupted offline-analysis evidence and all historical outcomes; no training or score-based retries.

- Matched evaluation completed: primary frozen 16/20, ordinary thread-4 control 11/20, supervised staged 16/20; staged +3 gained/−3 lost versus frozen, assembly-ever 18/20 versus 16/20. Ordinary thread-8 and thread-4 executed traces exactly match over 1,360 steps. All initial 400 fields match primary candidates to frozen. Historical frozen 13/20 and staged 12/20 remain unexplained. All four milestone apps ended. Preserve all repairs and 60 new rollout outcomes. See `MATCHED_EVALUATION_REPORT.md` in the experiment folder; no further training, supervised replica or final study was launched in this milestone.

- The user's “let's do all 3” authorizes `experiments/rich_supervision/IMPROVEMENT_STUDY_RUN.md`: three fixed weight blends with fresh references, three matched short P-initialized fine-tuning fits separating action anchoring and task-specific labels, and native validation/inference reports. This is a bounded improvement pilot; no sealed-test access or final four-arm study.

- The improvement blend stage completed all 100 native rollouts: fresh frozen 13/20, previous supervised 16/20, blends 25/50/75% = 16/14/15. Preserve all results and the retained 16/20 frozen replay. The next label stage passed 18 tests but stopped before fitting: persistent success had only one training positive. The recorded pre-fit repair in `IMPROVEMENT_STUDY_RUN.md` excludes only that loss in every arm, reuses exact label bytes, and uses bounded CPU-only work before the original three fits. No scored-rollout or fit retry; no sealed-test access.

- The three-improvement pilot is complete: 160 native rollouts on twenty familiar starts, blends 16/14/15, matched recipe 15, action-preserving 15, task-supervised 12. Fresh frozen 13/20 and retained frozen 16/20 remain separate; no robust task gain or checkpoint promotion. Anchoring lowered decoded-action drift 30% without task gain. The pre-fit label-support failure and CPU-only mask repair are preserved; persistence had one training positive and was excluded in every arm, hanging only ten. All three apps stopped. See `experiments/rich_supervision/IMPROVEMENT_STUDY_REPORT.md` and its final verification receipt; do not relaunch this completed pilot. No sealed test or final four-arm study.

- The subsequent “do all 34” is interpreted in context as all three proposed steps and authorizes `experiments/rich_supervision/COVERAGE_DURATION_RUN.md`: complete train/validation label coverage, seeded episode-noise-isolated repeatability checks on all thirty validation starts, and one continuous task-supervised P-initialized fit saved at fixed epochs 5/10/20, evaluated at two declared flow seeds. No sealed test or final four-arm study. Preserve original P action normalization and pretraining overlap.

- Coverage/duration study completed all three authorized steps: the repaired selection retains 280 eligible hanging and 233 persistent-success positives across 118/115 train demonstrations, versus 10/1 previously. The final-five-frame cutoff alone missed 83.9%/97.0%. All five binary losses pass support checks; real-artifact joins and independent per-episode persistence recomputation passed. Test labels remain untouched.

- All 270 declared rollouts completed, including two frozen seed-70007 repeats with exact full numeric/noise/input/video equality on distinct physical GPUs. The changed controlled protocol gives frozen 21/30 and 23/30 at seeds 70007/170007, fixed epoch 5 = 20/30 and 19/30, epoch 10 = 22/30 and 21/30, primary epoch 20 = 15/30 and 23/30. Keep frozen; no consistent gain or checkpoint promotion. Thirty familiar starts are reused at two flow seeds, not sixty independent demos; one fine-tuning seed and one continuous trajectory. Historical native variation remains unresolved and its results stay separate.

- The single fit completed in 773.63 seconds. All 5,120 gradient records, 4,864 active capped updates, frozen decoder/BN state, native reloads, original normalization/config bytes and checkpoint/source hashes were independently verified. All 29 canonical audit/noise/training tests passed without skips; local checks passed 91 with five Torch-module skips. An epoch is a 256-minibatch block, not a full data pass. This constrained recipe does not exhaust full-policy training options.

- The audit app, first repeatability app and durable controller all stopped; query exact recorded IDs because Modal's recent-app listing omits older stopped apps. Preserve the first app-stopped CPU submission error and its bounded continuation; no scored retries or duplicate training. Visual report, all 240 unique inference recordings (local port 4181), desktop/mobile playback checks and final artifact/shutdown receipts are under `experiments/rich_supervision/COVERAGE_DURATION_REPORT.md` and `evidence/modal/coverage-duration-20261020-v1/coverage_duration`. No pending ML calls remain; do not relaunch this completed study. Resource proxy $6.099 is not an invoice. Models, videos, full label caches and per-replan noise streams stay outside Git on the project Volume, with a small tracked SHA/size/location manifest. No sealed test, final four-arm study or RLM-resource changes.
