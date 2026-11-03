**Final handoff — 3 November 2026:** [Final paper and submission status](../../../docs/submission_20261102/FINAL_HANDOFF.md). Proceed with the prepared negative study; new simulator-start corrections remain future work. No submission has occurred and no experiment is queued. Historical statuses below are preserved and superseded by this handoff.

---

# Step 2 onward: making extra information useful in LeWAM

Latest: [fixed-TRAIN component gradients](COMPONENT_GRADIENT_REPORT.md) are complete;
prior robustness/corrected-label evidence was independently revalidated. Corrective
gradients are larger but not broadly opposed to ordinary gradients in the small
selected sample. Next: [prepare a matched pilot](next_steps/03_MATCHED_PILOT_PREPARATION.md),
including causal action-history wiring and native tests before any policy fit.

Completed next-item reports: [1. Action-history robustness](ACTION_HISTORY_ROBUSTNESS_REPORT.md) · [2. Corrected geometry/stage evidence](CORRECTED_LABEL_EVIDENCE_REPORT.md).

**Status: both local diagnostic plans complete; policy efficacy still unmeasured. No paid experiment.**
The completed RSS manuscript is **Step 1 — negative result**, frozen at
`1d55a0e5d7d1829f0139d3e08802cf2e2613bc3c`, PDF SHA-256
`e8ff53f3e8bf620990bb12c1895bc05c6d0cb03ec5f06ea9b74b9717644b5504`.
Its complete submission-candidate manifest is checked by the new audit; none of
its files are rewritten. The paper remains unsubmitted.

The objective is to establish that extra information improves task success
against the **same architecture and deployment inputs without that information**,
and also improves over the frozen reference. A better encoder alone is a different
finding. Keep the LeWAM joint world/action core. Sensors are allowed, with an
explicit distinction between real sensor inputs and privileged simulator fields.
Start on Square; require Tool Hang replication for a broader claim.

[Research steps](ROADMAP.md) · [First diagnostic contract](FIRST_DIAGNOSTIC_RUN.md) ·
[Measured information probes](INFORMATION_PROBES_REPORT.md) · [Evidence ledger](EVIDENCE_LEDGER.md) ·
[Incremental action results and next steps](INCREMENTAL_ACTION_REPORT.md) ·
[Transition audit and timing correction](ACTION_TRANSITION_REPORT.md) ·
[History robustness](ACTION_HISTORY_ROBUSTNESS_REPORT.md) ·
[Corrected label evidence](CORRECTED_LABEL_EVIDENCE_REPORT.md) ·
[Machine-readable registry](registry.json) · [Local source audit](local_audit_after_native.json) ·
[Native preflight](LOCAL_PREFLIGHT_REPORT.md) · [Cost template](first_stage_estimate.json)

## Implemented now

Latest measurements: the [history robustness report](ACTION_HISTORY_ROBUSTNESS_REPORT.md)
reuses all saved readouts on 167 actual corrective rows. Noise preserves a descriptive
visual advantage, but missing/delayed history causes large errors and the history-only
MLP is better at t−4. The [corrected label report](CORRECTED_LABEL_EVIDENCE_REPORT.md)
uses native-validated current-state targets with byte-identical features: best visual
geometry ridge MSE is 0.1698 versus causal persistence 0.0038; best visual nonlinear
stage accuracy/macro-F1 is 0.9399/0.9273. Fit/development only; audit was not rescored.

Next measure fixed-TRAIN component gradients before writing a matched policy contract.
No result yet establishes a task-success improvement over ordinary training or the
frozen reference.

- A versioned registry of 23 variants, ordinary/rich matched-pair generation,
  architecture identity, source-grouped fit/development/audit partitions and
  read-only verification of the frozen Step 1 package.
- A measured cache of 3,720 TRAIN-only windows covering all 120 ordinary episodes
  and all 190 successful corrections, including the 59 progress-only cases. The
  producer captures trunk/keypoint/projected/transformer features with causal
  checks and fixed-noise deployment conditioning; no training set or policy was created.
- Fit-only normalization, ridge/nonlinear regression and calibrated classification
  probes with development-only selection and episode-grouped audit scoring. Geometry
  and stage information is strong relative to mean/prior baselines; corrective-action
  readouts remain behind previous-action persistence. See the measured report.
- Optional Torch adapters for ResNet keypoints/channel pooling/spatial grid tokens,
  frozen/tail/full encoder training, projector normalization, causal sensor fusion,
  geometry heads and versioned checkpoint loading. Existing native configs supply
  DINOv3/ViT, width/depth, latent/history/horizon and action/state-head variations.
- A LeWAM wrapper retains joint action/world/SIGReg objectives, converts spatial
  cells into explicitly ordered logical views, and exposes representation hooks.
  Disabled auxiliary loss bypasses auxiliary targets completely.
- Cost estimation from measured timings and dated prices; unknown costs stay null.
  Deterministic development shortlisting retains at most two candidates per family.
  None of these tools submits cloud jobs or treats a shortlist as permission.

## What is still pending

No matched ordinary/rich policy fit, scored rollout, fresh confirmation or
task-success improvement has been produced. Component-wise ordinary/corrective
gradient measurements, data-label quality analysis, targeted architecture/supervision
changes and Tool Hang replication remain pending. The previous mechanism gate remains
unmeasured, and its consumed no-retry authorization is not reopened.

Conditional implementations are explicit in `registry.json`: video encoders,
DINO patch tokens, structured task/residual latents, transformer-attached labels,
semantic distillation, action residuals, new camera/depth streams, stage-balanced
sampling, all-190 training-set materialization and new native training/evaluation orchestration.
These branches follow diagnosis and a selected stage, rather than an automatic
full grid. DINO/ViT pretrained/native configurations still need their own pinned
runtime and preprocessing validation. Existing models are not silently converted.

## Local commands

Run from the repository root. Each output path must be new; receipts are never
replaced. The examples write outside Git to keep repeated local checks separate.

```sh
.venv/bin/python scripts/rich/research_program.py list
.venv/bin/python scripts/rich/research_program.py audit --output ../artifacts/research_v2/audit.json
.venv/bin/python scripts/rich/research_program.py pair keypoints_64 --supervision geometry --output ../artifacts/research_v2/pair.json
.venv/bin/python scripts/rich/research_program.py estimate --profile experiments/rich_supervision/research_v2/profile_template.json --scope experiments/rich_supervision/research_v2/first_stage_scope.json --output ../artifacts/research_v2/estimate.json
/tmp/lewam-native-preflight/bin/python scripts/rich/research_cache.py plan --mode full --contract /path/to/new_contract.json
/tmp/lewam-native-preflight/bin/python scripts/rich/research_cache.py fetch --mode full --contract /path/to/new_contract.json --assets /path/to/assets
MUJOCO_GL=egl /tmp/lewam-native-preflight/bin/python scripts/rich/research_cache.py run --mode full --contract /path/to/new_contract.json --assets /path/to/assets --dataset /path/to/demo_v15.hdf5 --output /path/to/new_cache --device cuda
.venv/bin/python scripts/rich/research_program.py probe --manifest /path/to/feature_manifest.json --output ../artifacts/research_v2/probes.json
.venv/bin/python scripts/rich/research_program.py shortlist --results /path/to/development_results.json --output ../artifacts/research_v2/shortlist.json
.venv/bin/python -m pytest tests/rich_supervision/test_research_program.py -q
# With Torch/torchvision/stable-pretraining available:
python -m pytest tests/rich_supervision/test_research_models.py -q
```

`base_model.json` is an explicit construction recipe, not a replacement for the
historical checkpoint's configuration bytes. Use `example_matched_pair.json` for
the concrete pair schema; geometry pairs include the same 12D auxiliary head
in both arms, disabled in the ordinary objective. Schedules remain unexecuted
and must be profiled/locked.

## Cached-feature interface

An NPZ has `episode_ids`, `case_ids`, `steps`, `targets[N,D]`, boolean `valid[N,D]`
and one `[N,F]` array per feature stage. Optional `previous_targets[N,D]` supplies
a causal persistence baseline. String identities use NumPy string arrays, not
pickled objects. Repeated takeovers remain grouped by their original episode;
duplicate episode/case/step rows are rejected.

Its JSON manifest declares version `lewam-feature-cache-v2`, `evidence_kind`
(`real` or `synthetic`), relative `arrays`/`split` paths and their file SHA-256s.
`features` maps each NPZ feature key to all `CACHE_FIELDS` from
`lewam/rich_supervision/research_program.py`, plus `cache_key=cache_identity(...)`. Explicit `conditioning` distinguishes
observations-only features, fixed-noise deployment forwards, privileged diagnostics
and action-conditioned world diagnostics. Future images/target actions are rejected
as feature inputs; transformer probes cannot silently use teacher-forced actions.
The split is the `adaptation_split` in `local_audit_final.json` written as its own JSON.
No legacy validation/test or fresh confirmation row is permitted. Probes are
readouts of existing TRAIN representations and disclose source-pretraining exposure.
Each feature producer must verify causal image/state alignment before caching;
metadata cannot prove that a mislabeled array was actually produced correctly.

## Model interface and compatibility

`resolve_config(base, variant)` validates and hashes an architecture;
`ResearchLeWAM(resolved)` builds it without changing native source files.
`encode_images` accepts normalized `[batch, physical_view, time, channel, H, W]`
images; `encode_history` additionally accepts a boolean history mask and, when
configured, aligned normalized `[batch,time,sensor_dim]` sensor history.
`predict_actions` takes only causal observations and delegates to native inference.
`loss_terms` requires explicit image/future/action tensors and validity masks;
world/SIGReg objectives remain active by default. Sensor fields are only fused
into history, never drawn from future targets. Auxiliary targets are training-only.

Spatial cells have stable row-major positions and become logical views in native
attention, future targets and masks. The current grid adapter supports ResNet;
DINO patch-token support is a separate pending implementation. Sensor token
attention is a per-timestep cross-attention adapter before the joint transformer,
not new temporal tokens inserted into the native attention layout.

Research checkpoints include the resolved configuration and architecture hash;
loading incompatible shapes/configuration fails before loading weights. Legacy
checkpoints keep the native loader. A source-to-research initialization map must
be explicitly reviewed when preparing a real continuation; no `strict=False`
partial load is provided.

The proposed proprioception vector is arm joint positions (7), joint velocities
(7) and gripper positions (2). This dimension is a proposed robot-specific contract,
not evidence that every stored dataset has those channels. Exact object poses,
native contact/success and controller phases remain privileged diagnostics.

## Funding boundary

The user selected **costed stages, cap later**. There is no new spend cap, cloud
launcher or automatic continuation. The native preflight ran locally in 21.4 seconds;
it used no paid cloud job. Local saved-data analysis is available for the next stage.
The older cloud estimate remains unknown and is not an estimate of local expense.
Existing unused reservations and consumed approvals do not fund further paid work.
