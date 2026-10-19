# LeWAM rich supervision: implementation and experiment plan

**Prepared:** 2026-10-18
**Status:** Audit, real-data Modal bootstrap, and sustained resource profiling completed. The initial P seed-42 baseline completed: 120 epochs and 39/50 native TC successes (78%). Rich-supervision experiments remain pending. See [implementation status](IMPLEMENTATION_STATUS.md).
**Primary task:** Tool Hang, task completion (TC), scene camera only.
**Decision:** Implement a staged grounding pilot, then a controlled four-arm study if feasibility and label-quality gates pass.
**Source proposal:** `/mnt/c/Users/kevor/Documents/LEWAM_RICH_SUPERVISION_AGENT_PLAN.md` (Windows: `C:\Users\kevor\Documents\LEWAM_RICH_SUPERVISION_AGENT_PLAN.md`). This document revises that proposal; the original remains unchanged.

**Source proposal SHA-256:** `5399845d4952f3f3d47bf057ab207829444ef2c51b566c4e6ca51b599d185ca7`.

## 1. Objective and boundaries

Determine whether object grounding and frozen semantic-teacher supervision improve the visual representations used by LeWAM's action policy, closed-loop task success, and action-conditioned physical-state prediction.

The primary endpoint is **closed-loop TC success on held-out Tool Hang episode initializations**. Perception accuracy and teacher similarity are supporting diagnostics, not substitutes for control performance. Held-out initializations from the same demonstration dataset establish within-task generalization, not novel-task or real-world generalization.

The work has two separate protocols:

- **P — upstream reproduction:** unmodified, pinned LeWAM TC behavior, including its original sampling, normalization, augmentation, checkpoint selection, and evaluation. Establish that the release works and document differences from reported results.
- **Q — controlled held-out study:** identical episode splits, training-only normalization, explicit evaluation episodes, reproducible augmentation, and training budgets across A/B/C/D. This is the primary research experiment and is not an exact paper replication.

Use the existing Physical AI project as a source of reusable annotation code and provenance practices. Do not use excavator images or unaligned commands as Tool Hang training examples. Drawer Cleanup and excavator transfer remain follow-ups.

### Questions and hypotheses

| Question | Evidence required |
|---|---|
| Does grounding improve useful representation content? | Object geometry becomes more decodable from the final policy latent on held-out data. |
| Does semantic distillation help control? | C improves paired rollout success over A; cosine similarity alone is insufficient. |
| Are the objectives complementary? | D improves over relevant single-objective arms, with uncertainty reported. |
| Does dynamics improve? | Predictions improve in common physical units or reviewed image coordinates under matched probe conditions. |
| Is annotation effort justified? | Benefit is reported alongside annotation time, coverage, training cost, and failure cases. |

No hypothesis is assumed true. Geometry supervision is the first pilot because it most directly targets the proposed control benefit. Semantic invariance may suppress small but important geometric changes; this is a risk to test.

## 2. Evidence reviewed and remaining verification

Source pages below were inspected during planning. They refer to moving upstream branches; Phase 0 must resolve and record immutable commits and model/data revisions before implementation.

| Source | Planning implication |
|---|---|
| [Reproduction instructions](https://github.com/MinghaoFu/lewam/blob/main/docs/REPRODUCE.md) | Released checkpoints are GR; TC requires its own training and evaluation protocol. |
| [Training entrypoint](https://github.com/MinghaoFu/lewam/blob/main/scripts/train_lewam.py) | Preserve vanilla training; explicitly implement RNG-complete resume and a common checkpoint rule for Q. |
| [Encoder implementation](https://github.com/MinghaoFu/lewam/blob/main/lewam/models/encoders.py) | The default visual path includes random crops and a spatial-keypoint bottleneck. Auxiliary region features and the final latent require separate evaluation. |
| [Model implementation](https://github.com/MinghaoFu/lewam/blob/main/lewam/models/lewam.py) | Preserve causal action/state attention routing and the existing state/action objectives. |
| [Dataset implementation](https://github.com/MinghaoFu/lewam/blob/main/lewam/train/datasets.py) | Q needs episode-aware sample selection and training-only fitted action statistics. |
| [Evaluation episode sampler](https://github.com/MinghaoFu/lewam/blob/main/lewam/eval/episodes.py) | Q must supply an explicit held-out initialization manifest rather than rely on global sampling. |
| [Base training config](https://github.com/MinghaoFu/lewam/blob/main/configs/train/base.yaml), [TC config](https://github.com/MinghaoFu/lewam/blob/main/configs/train/tc.yaml) | Snapshot resolved configuration and distinguish paper defaults from resource adaptations. |
| [Dataset guide](https://github.com/MinghaoFu/lewam/blob/main/docs/DATA.md) | Keep source HDF5 immutable; memory-mapped decompressed frames are a practical local option. |
| [Installer](https://github.com/MinghaoFu/lewam/blob/main/install.sh) | Audit dependency installation and pin transitive Git dependencies before expensive runs. |
| [Tool Hang evaluation config](https://github.com/MinghaoFu/lewam/blob/main/configs/eval/toolhang.yaml) | Preserve task success checks, state restoration, and effective rollout budgets. |
| [EmbeddingGemma-2 model card](https://huggingface.co/google/embeddinggemma-2) | Use frozen offline image embeddings; pin supported image preprocessing, precision, prompts, and model revision. |

Reference material to audit during implementation:

- [LeWAM project](https://le-wam.github.io/) and [paper](https://arxiv.org/abs/2610.12818).
- [Tool Hang dataset](https://huggingface.co/datasets/LeWAM/lewam-toolhang) and [GR checkpoint](https://huggingface.co/LeWAM/lewam-toolhang).
- [Physical AI write-up](https://huggingface.co/blog/herooooooooo/building-richer-data-for-physical-ai), [reviewer](https://huggingface.co/spaces/herooooooooo/physical-ai-scene-review), [implementation closeout](https://huggingface.co/spaces/herooooooooo/physical-ai-scene-review/blob/main/blog/docs/implementation-closeout.md), and [research note](https://huggingface.co/spaces/herooooooooo/physical-ai-scene-review/blob/main/blog/docs/richer-supervision-physical-ai-research.md).

The original proposal quotes Tool Hang TC success of 80.0 ± 3.5%. Treat this as a reference requiring paper-table verification, including the meaning of the seeds and dispersion. Do not infer independent training replicates from an evaluation-seed table.

### Local snapshot, not a training readiness claim

- Workspace: `/home/hero/lewam_richer`; no project source was present when reviewed.
- Approximately 579 GiB of filesystem space was available; system memory was about 27 GiB total and 26 GiB available. Recheck before acquisition.
- `nvidia-smi` reported GPU access blocked by the operating system. This does not establish that no GPU exists; accessible CUDA hardware remains unverified.
- MuJoCo rendering, teacher image inference, dataset access, and upstream imports have not been tested.
- Do not install dependencies, download large assets, provision cloud compute, or launch training merely by executing this planning document. These belong to the implementation stage when requested.

## 3. Execution contract

When implementation is requested, proceed stage by stage through the gates below. Maintain `IMPLEMENTATION_STATUS.md` with completed work, evidence paths, blockers, and exact next commands.

1. Preserve the original proposal and existing user projects. Work in a dedicated checkout and experiment branch when Git permits it; do not alter protected workspace metadata.
2. Pin code, dependency, dataset, ontology, annotation, teacher, split, and evaluation revisions.
3. Keep source data and generated artifacts outside tracked source. Do not store credentials in manifests or logs.
4. Hosted labeling and paid/cloud jobs default off. A later request for a specific paid run must establish its provider, hardware, duration, and spend ceiling before launch; ordinary local implementation needs no repeated confirmation.
5. Synthetic fixtures are for software validation only. Mark their receipts as synthetic and exclude them from benchmark tables.
6. Human review means actual recorded human decisions. An automated checker may create a review queue but cannot mark it human-approved.
7. If one dependency is blocked, finish independent software and fixture checks. Do not mark a gated experiment complete.
8. Record failures and negative results. No invented metrics, guessed runtime claims, or silent protocol substitutions.

## 4. Protocols, splits, and experimental arms

### 4.1 P: upstream reproduction

Pin a clean checkout and reproduce one TC seed, 42, end to end before feature training. A released GR checkpoint may be used for an earlier simulator smoke test, with GR clearly labeled.

Retain original P behavior even where Q improves experimental hygiene. Log any resource overrides such as memory mapping; verify their sample equivalence. If batch size, precision, or training schedule must change, call the result an adapted baseline and describe the deviation.

One successful TC run is the initial implementation gate. A three-training-seed reproduction is a separate expansion, not a hidden prerequisite for writing all extension code. Diagnose gross failures before the pilot; a moderate reference-score difference is a documented research finding, not an indefinite implementation blocker.

### 4.2 Q: controlled episode-held-out experiment

Default split for a verified 200-episode release:

| Partition | Episodes | Permitted uses |
|---|---:|---|
| Train | 120 | Base training, auxiliary labels, teacher targets, probe fitting, fitted normalization. |
| Validation | 30 | Label filtering, pilot decisions, checkpoint selection, teacher diagnostics, probe hyperparameters. |
| Test | 50 | Final physical-state/perception metrics and closed-loop evaluation after configuration lock. |

These counts are a proposed design, not a claim about downloaded data. Confirm the release count; if it differs, freeze a revised split before any model fitting. Keep at least 50 unique test episodes if retaining a 50-initialization Q evaluation.

- Use an independent split seed, default 20261018, stable sorted episode IDs, and a serialized split manifest. Do not regenerate splits from training seeds.
- Group duplicates and any known trajectories sharing an initial-state lineage before assignment. Inspect exact duplicate images/states and source provenance; document unresolved lineage uncertainty.
- Build history, actions, and future targets wholly within the assigned episode. Padding must never cross an episode boundary.
- Fit action statistics, class weights, probe scaling, and confidence thresholds without test examples. Use training rows for action normalization; reject nonfinite values and record counts.
- Preserve the original HDF5; use index manifests rather than rewriting data to hide partitions.
- Q evaluation restores exactly the 50 test initializations. A training split file alone is insufficient: the evaluator must enforce the allowlist.
- Store initial-state hashes, episode/model-XML identifiers where applicable, start steps, action limits, success-check version, and effective horizon. Preserve upstream budget semantics unless a separately labeled experiment changes them.
- A held-out test example may be annotated before final evaluation under a frozen ontology, but its images, labels, and metrics must not enter training, pilot selection, or threshold tuning. Keep test gold sealed from the modeling workflow.

### 4.3 Core arms

| Arm | Base model | Additional supervision | Interpretation |
|---|---|---|---|
| A | Q LeWAM TC | None | Matched controlled baseline. |
| B | Same | Object boxes and valid presence; class loss only if meaningful | Grounding benefit. |
| C | Same | Whole-observation image embedding distillation | Teacher benefit without annotated boxes. |
| D | Same | B plus C | Combined objectives. |

**Whole-observation** means the exact augmented observation supplied to the student, including its crop. It is not an object crop. C must not use annotation boxes to choose regions or decide which frames receive teacher supervision. Use all training frames as the default teacher population.

Optional later arms, excluded from the required 12-run core:

- **C-region / D-region:** teacher object crops aligned with student ROI features. Explicitly uses boxes even without a box-regression loss; it is not a box-free semantic treatment.
- **E:** shuffled image-teacher assignments within the training partition, using the same head and mask coverage. A regularization/alignment control, not proof of semantic causality by itself.
- **F:** frozen final-latent probes with equal capacity and optimization budgets across trained arms.
- **B-oracle:** simulator-derived geometry, only if restoration and projection can be validated. Separates annotation quality from objective value; never silently mixes oracle and pseudo labels.

Core training seeds: 42, 0, 1. Pilot training seed: 7. Use a common validation rollout manifest for pilot selection. Final evaluation uses the same test initialization manifest across every trained model and a separately recorded policy/environment RNG seed per training replicate, default 10042, 10000, 10001 respectively. These seed assignments are paired across arms; additional policy-noise replicates are an optional, separately budgeted extension.

## 5. Repository and artifact design

Suggested structure; adapt module placement after the pinned checkout is inspected:

```text
lewam/                              # pinned upstream checkout + experiment branch
  lewam/rich_supervision/
    schema.py                       # records, validation, versioning
    indexing.py                     # immutable frame/episode/view joins
    splits.py                       # episode grouping and train-only statistics
    transforms.py                   # crop records, box transforms, visibility
    datasets.py                     # upstream-compatible enriched batches
    annotations.py                  # imports, validity, confidence masks
    teacher_cache.py                # offline cache contracts and reading
    heads.py                        # fixed-slot grounding and latent projection
    losses.py                       # masked objectives
    reproducibility.py              # RNG streams, checkpoint state
    evaluation.py                   # allowlists, receipts, physical-state probes
  configs/rich_supervision/
    pilot.yaml
    controlled.yaml
    arms/{a,b,c,d}.yaml
  scripts/rich/
    audit.py
    inspect_data.py
    make_splits.py
    prepare_annotations.py
    validate_annotations.py
    build_crop_bank.py
    precompute_teacher.py
    train.py
    evaluate.py
    probe.py
    report.py
  tests/rich_supervision/
  experiments/rich_supervision/
    README.md
    IMPLEMENTATION_STATUS.md
    protocol.yaml
    planned_runs.yaml
    results.schema.json
    environment_report.md
    upstream_audit.md
    source_reuse_matrix.md
    FINAL_REPORT.md
```

Keep generated material under a configurable `$STABLEWM_HOME`, preferably in the writable workspace or another authorized storage root:

```text
datasets/                 # immutable original files and source manifests
decomp/                   # fingerprinted decoded frame arrays
splits/                   # immutable P/Q manifests
annotations/              # ontology, imports, review decisions, accepted labels
crop_banks/               # offsets and hashes; do not duplicate crop PNGs by default
embeddings/               # model/transform/split-scoped arrays and indices
checkpoints/              # P/Q, arm, seed, config hash
eval/                     # rollout outcomes and selected videos
results/rich_supervision/ # run receipts, metrics, plots, failure gallery
```

Every run has a unique ID containing protocol, arm, seed, and resolved-config hash. Resume only when immutable input hashes match. Evaluation must use the checkpoint hash, not just a directory name.

## 6. Data and annotation contracts

### 6.1 Identity and provenance

Frame identity is `(dataset_sha256, episode_id, frame_index_episode, camera_view)`, with verified global row and decoded RGB hash. Object identity appends an annotation ID stable across export/import. Track identity is optional and never inferred from array order.

Required annotation fields:

```yaml
schema_version: 1
dataset_id: LeWAM/lewam-toolhang
dataset_revision: REQUIRED
dataset_sha256: REQUIRED
episode_id: REQUIRED
frame_index_episode: REQUIRED
frame_index_global: REQUIRED
camera_view: pixels
image_sha256: REQUIRED
image_width: 224
image_height: 224
annotation_completeness: partial  # exhaustive | partial | none
ontology_version: REQUIRED
objects:
  - annotation_id: REQUIRED
    class_id: REQUIRED
    instance_role: REQUIRED_IF_FIXED_SLOT
    bbox_xyxy: REQUIRED_IF_LOCALIZED
    coordinate_system: original_pixel_xyxy
    visibility: visible          # visible | partial | occluded | unknown
    presence: present            # present | absent | unknown
    confidence: REQUIRED_FOR_PSEUDO_LABEL
    review_status: model_generated
    mask_ref: null
    track_id: null
producer:
  name: REQUIRED
  version: REQUIRED
  source_revision: REQUIRED
review_receipt: null
```

Unknown class, unknown presence, occlusion, no annotation, and observed absence have distinct meanings. Omitted objects in partial labels are not negatives. Reject malformed source boxes; transformed boxes clipped by a valid image crop are legitimate and must retain their visibility fraction.

### 6.2 Annotation scope and human review

1. Inspect training scenes and define a minimal ontology from observed entities. Do not assume one object per class until the inventory has been checked.
2. Begin with one reliably identifiable task-relevant object for the grounding pilot; expand to a small set of unique roles if warranted. Exclude tabletop/background from the initial objective unless evidence shows a useful purpose.
3. Audit existing local generators, COCO adapters, masks, and review receipts read-only. Classify each component as reusable, adaptable, or unavailable with exact paths.
4. Generate local proposals or import compatible labels. If no suitable local detector exists, produce a manual review queue rather than fabricate labels.
5. Use a proposed 200-frame gold budget: 40 train, 80 validation, 80 sealed test frames, spanning at least 10 episodes per partition where possible. Sample temporal bins, visibility conditions, and object configurations; the test sampler must be fixed without inspecting model errors.
6. Audit a subset with an independent second reviewer when available. Otherwise disclose single-reviewer limitations; record disagreement and adjudication rather than calling pseudo-label agreement ground truth.
7. Training gold may be used for training; validation and test gold may not. Fit proposal confidence filters on validation gold only, then freeze them.
8. Expand training annotation coverage beyond the gold audit through local labeling. Initial coverage target: at least 40 training episodes with 20 temporally distributed frames each. This is a pilot starting point, not a sufficiency claim; log effective labeled examples per epoch and expand if auxiliary batches are mostly empty.

Proposed pilot quality gates, finalized before control outcomes are inspected: at least 90% reviewed precision and median box IoU at least 0.75 for each retained role, with sample counts and uncertainty. Report recall and missing instances even when only positive labels are trained. If a role has too few reviewed examples, gather more evidence or exclude it explicitly. These thresholds are engineering choices, not universal scientific standards.

Never rebalance the base action-training sampler toward labeled frames only in B/D. All arms see the same base sample order. Reduce auxiliary sparsity by collecting more labels; any separate auxiliary-only update schedule is a new treatment requiring a matched control.

### 6.3 Coordinate validation

Test RGB/BGR, HWC/CHW, xywh/xyxy, normalized/pixel units, view IDs, per-image crop offsets, padding, and flattened batch order. Validate exact joins across both history frames and future-state frames even though V1 auxiliary losses use only the current history frame. Include hand-constructed corner boxes and objects partly or fully outside a crop.

## 7. Augmentation and teacher-cache design

### 7.1 P augmentation remains unchanged

The upstream encoder currently uses a 202-pixel crop of a 224-pixel image, random during training and centered during evaluation. The implementation must expose crop metadata when rich supervision is enabled without changing vanilla crop sampling or consuming additional vanilla RNG draws when disabled.

### 7.2 Q uses a reproducible finite crop bank

Exact offline teacher targets and unbounded random augmentation do not naturally coincide. Use a small, explicit crop bank in Q for **all four arms**, including A:

- Default `K=4` training crops per original frame: one centered offset and three distinct uniformly sampled valid offsets, generated by a stable hash of dataset revision, frame identity, and crop-bank seed.
- Store offsets, dimensions, and transform-version hashes. A stable hash means a specified algorithm such as SHA-256, not process-randomized Python `hash()`.
- Choose the crop index from a stateless schedule keyed by training seed, epoch, sample identity, occurrence index, frame slot, and camera. Freeze that schedule across arms for a seed.
- Generate crop choices for all base-model image slots, including future targets, regardless of whether an auxiliary head is enabled. Teacher distillation applies only to the newest valid history frame in V1.
- Validation and rollout use the centered crop. All arms retain the same image normalization and input shape.
- Store teacher embeddings for the exact selected whole-observation RGB crop, before student normalization. Teacher-specific resize/normalization is part of its versioned preprocessing.
- No geometric or photometric augmentation beyond the crop bank in V1. Adding it later requires a declared target-consistency rule and matched arms.

This deliberately changes Q augmentation diversity relative to P. Record it prominently. An A-only unrestricted-crop sensitivity run is optional and budgeted separately. If finite-bank A behaves poorly in the pilot, revise K or the design before locking Q, then rerun affected pilots.

For B/D, transform original boxes into the selected crop coordinates, intersect with image bounds, and compute retained-area fraction. Proposed starting rule: supervise box regression only when at least 80% of the source box remains; freeze the threshold using validation annotation diagnostics. A crop hiding an object does not establish physical absence. Mask uncertain presence/class targets separately from the box mask.

### 7.3 Frozen teacher contract

Use `google/embeddinggemma-2` at an immutable revision after a small image/text inference smoke test. Follow its model card rather than assuming an API. Select image+text modules if supported; use bf16 on supported hardware or fp32. Avoid fp16 teacher inference. Keep teacher dependencies isolated from the LeWAM runtime.

Store full 768-dimensional L2-normalized image embeddings as float32 initially. Text description embeddings support diagnostics only; documented text prefixes do not apply to image inputs. Compression is a later storage ablation, not part of the initial core comparison.

Cache keys include:

```text
dataset revision + source RGB hash + frame/view identity
+ crop-bank version + crop offset/size + teacher preprocessing hash
+ teacher weight revision + runtime precision + embedding dimension
```

For optional region targets, also include annotation version, object ID, box coordinates, margin, and clipping policy. Changed labels must invalidate region entries but need not invalidate whole-observation embeddings.

Use sharded contiguous arrays or an equivalent indexed format. Write shards atomically; retain checksums, row counts, expected coverage, extraction runtime, and failure records. Missing, stale, duplicate, nonfinite, or wrong-dimension entries fail validation. Training must never silently substitute a zero vector or fetch a teacher model from a worker.

Run the teacher in evaluation/inference mode. Test repeated inference within declared numeric tolerances on the same pinned runtime; do not promise cross-hardware bitwise identity. Verify norms and finite values, and measure image/text retrieval on validation gold with challenging alternatives. Top-5 is uninformative if the ontology has five or fewer classes; report top-1, per-class confusion, and hard-negative margins instead.

The C/D teacher population is determined by training frame identity, not label availability. Cache validation targets separately. Test teacher diagnostics, if desired, run only after configuration freeze and remain separate from training cache access.

**Teacher gate:** valid aligned cache; no split leakage; reviewed retrieval exceeds the relevant trivial baseline sufficiently to motivate the hypothesis. If semantic diagnostics fail, complete and report the grounding study; describe C/D as deferred rather than force a four-arm semantic claim.

## 8. Model integration and losses

### 8.1 Preserve the base model and causal path

Keep base loss weights and SIGReg behavior from the resolved upstream configuration:

```text
L_total = L_base + w_box L_box + w_presence L_presence
                     + w_class L_class + w_embed L_embed
```

V1 auxiliary losses operate on the current observation. Future observations remain permissible supervised targets for the original dynamics objective; they must not become policy inputs. Preserve the existing attention masks and verify policy predictions are invariant to forbidden future/clean-action inputs when noise and legal inputs are held fixed.

The policy consumes the same image-history latent interface in A/B/C/D. Teacher embeddings, human boxes, simulator states, and annotation confidence are training targets only. At inference, remove auxiliary computation from the policy path and measure both policy latency and full diagnostic-model latency separately.

### 8.2 Grounding head: smallest useful implementation

Start B with a small head on the **final current-image latent**, so the objective directly shapes information delivered to the policy. Predict one normalized box for a verified unique object role. If the pilot justifies more roles, use one fixed slot per unique role with independently masked presence and box outputs.

This fixed-inventory design can predict multiple known roles without a generic detector. It cannot represent arbitrary repeated instances. If scene inspection reveals repeated indistinguishable roles, use explicit assignment with a set-prediction head or limit the pilot inventory; do not silently choose whichever instance is nearest.

- Box parameters: normalized center and size with a declared conversion to xyxy; enforce numerical validity and log invalid predictions. Use SmoothL1 plus GIoU with independently configured coefficients.
- Presence: binary loss only for known present/absent states. Occluded/unknown targets are masked according to the reviewed policy.
- Class: omit a trivial classifier when the slot already fixes the only class. If the scene supports meaningful class alternatives, add a masked cross-entropy objective and document the ontology.
- Normalize each component by its own valid-target count. A batch with no valid targets yields a graph-compatible zero loss, not NaN or a fake negative.
- Log raw loss, weighted loss, valid counts, coverage, and encoder gradient contribution.

A spatial-map/ROI head is a later alternative if the latent head cannot fit valid examples. Give that architecture a separate config and run identity. Any gain in a spatial head must also be tested with probes on the final latent; bypassing the policy bottleneck can otherwise produce misleading detection improvements.

### 8.3 Teacher head

For the core C/D arms:

```text
e = frozen_cached_teacher(exact_current_observation_crop)
s = normalize(MLP(final_current_image_latent))
L_embed = mean_valid(1 - dot(s, e))
```

Use a modest projection head with fixed architecture across C/D. Record its parameter count. Normalize with an epsilon and monitor near-zero vectors. Keep teacher targets detached and confirm teacher parameters are absent from the training optimizer and checkpoint.

Monitor student variance, covariance/effective rank, teacher cosine, and final-latent geometry probes. A powerful projection head can absorb the objective without useful control changes, so cosine is never the sole success criterion.

For optional region distillation, ROI features must correspond to the same crop and object region as the cached teacher target. Gold ROI boxes supplied only to an evaluation head constitute privileged localization; report such results separately from autonomous detection.

### 8.4 Compatibility and optimizer requirements

- Disabled rich mode uses the original module path and does not instantiate random auxiliary parameters, load labels, or change data sampling.
- With every auxiliary weight zero, bypass auxiliary computation and data dependencies. Protocol selection remains explicit: P retains vanilla behavior; Q retains its declared split, normalization, and augmentation changes even when all heads are disabled.
- Q-A is the controlled baseline with Q split/augmentation; it is not the zero-change P baseline.
- Build or load shared model parameters before head initialization; isolate auxiliary initialization RNG. Save a shared-initialization hash for every paired seed.
- Put every trainable auxiliary parameter into an explicit optimizer group. Assert parameter coverage, no duplicates, and intentional weight-decay/LR behavior.
- Preserve base gradient clipping. Log per-objective encoder gradient norms on fixed diagnostic batches before clipping; optionally measure gradient cosine conflict without imposing a new gradient-surgery method.
- Define schema-versioned enriched checkpoints. Vanilla checkpoints load through the original path; rich checkpoints require matching architecture metadata. No unrestricted `strict=False` that silently drops incompatible weights.

### 8.5 Pilot weight selection

Use seed 7, training data, validation annotations, and validation rollouts only. First verify one-batch overfit. Then calibrate each auxiliary loss coefficient against base encoder gradient magnitude on fixed batches; use a target ratio near 0.1 as a starting engineering heuristic.

Pilot budget: at most six short fits, each up to 10 epochs:

1. A short baseline.
2. B with calibrated grounding weight.
3. B with a 3× lower or higher weight, chosen from gradient/validation diagnostics by a recorded rule.
4. C with calibrated teacher weight, if its gate passes.
5. C with one alternative scale.
6. D combining the selected weights.

Use at most 20 validation initializations per fit for pilot rollouts. These short fits select stable, non-destructive settings; they do not establish final superiority. Prefer the lower auxiliary weight when validation differences are unresolved. If D requires further search, declare a bounded pilot extension before running it. A Cartesian product of every box/class/embedding coefficient is outside the default budget.

## 9. Reproducibility, checkpoints, and experiment lock

Keep separate, recorded sources of randomness for split generation, shared initialization, auxiliary initialization, base sample order, crop selection, flow noise/dropout, label proposals, and evaluation. Where upstream APIs do not accept generators, use a scoped RNG mechanism and verify the intended behavior.

For Q, require identical shared initial parameters, sample IDs, crop IDs, and permitted training-step counts across paired arms. Match minibatch composition even when B/D have sparse labels. A zero-weight auxiliary branch must not perturb these sequences.

Full checkpoints include model, auxiliary heads, optimizer, scheduler, current epoch/step, best metric, Python/NumPy/Torch CPU/CUDA RNG states, sampler state or deterministic reconstruction metadata, manifest hashes, and environment fingerprint. Update best-metric state before serializing it.

V1 guarantees verified resume at completed epoch boundaries on the same pinned runtime. Use deterministic per-epoch sampling and per-sample augmentation so worker prefetching does not make replay ambiguous. Mid-epoch exact resume is deferred unless sampler position and prefetched-batch semantics are implemented and tested. If numerical nondeterminism remains, report the tolerance and scope; do not call it bitwise exact.

Select checkpoints by the same validation **action** objective for every arm, never by total auxiliary-weighted loss. Q uses a fixed validation sample order and dedicated repeatable validation noise/crop schedule. Upstream P keeps its original selection behavior. Predeclare whether the final checkpoint or best checkpoint is primary; default is best validation action checkpoint, with final checkpoint as a sensitivity result if evaluated.

Before final training, freeze:

- Upstream and extension commits, environments, runtime backend, and precision.
- Dataset, split, action-statistics, ontology, accepted-label, crop-bank, and teacher-cache hashes.
- Architecture and all objective weights, optimizer/schedule, batch size, total epochs/updates, and checkpoint selection.
- Evaluation manifests, budgets, success criterion, rollout RNG seeds, failure classification, and statistical procedure.
- Practical improvement threshold, default **+5 percentage points** for a promising signal, explicitly a decision threshold rather than a power guarantee.

Write a dated lock receipt. If a bug invalidates a run, version the lock and rerun all affected arms. Never fix only the disadvantaged treatment while retaining incomparable results.

## 10. Evaluation and statistical analysis

### 10.1 Closed-loop task success

For Q, evaluate every final model on the same 50 test initializations, preserving the task's native success check and effective rollout budget. Run one policy-noise replicate per initialization by default. Verify repeated state restoration reproduces the expected observation under the pinned simulator.

Each rollout receipt contains protocol, arm, training seed, evaluation seed, initialization ID/hash, checkpoint/config hashes, success, steps, termination reason, runtime, and optional video path. Keep simulator failures distinct from valid task failures. Apply a fixed retry policy to infrastructure errors; never rerun valid failures until they succeed.

Report:

- Success fraction for each training seed and arm.
- Mean and sample standard deviation across training seeds.
- Paired changes in percentage points for D−A (primary), B−A and C−A (secondary), and D−B/D−C (complementarity, exploratory).
- Per-initialization paired outcomes and failure categories.

Rollout repetitions and shared initializations are correlated. Wilson intervals may describe a single run's binomial approximation, with that limitation stated. Do not pool all rollouts into an independence claim about training-seed robustness.

For differences, use a paired crossed bootstrap that resamples training-seed pairs and initialization IDs while retaining arm pairing and the shared initialization structure; include noise replicates as a nested level if added. With only three training seeds, bootstrap intervals remain unstable: publish per-seed effects and call the study initial evidence. Predefine expansion to five total seeds when the practical decision remains unresolved and the budget permits; do not stop early because one favorable seed appears.

Do not use final test results to select a new weight or the most favorable checkpoint. Any post-test revision becomes a clearly labeled follow-up experiment with a fresh evaluation strategy.

### 10.2 Perception and representation

- Evaluate box IoU, normalized center error, known-presence accuracy, and coverage on sealed reviewed test frames.
- For a fixed-role head, use fixed-role localization metrics; only claim detection mAP if detection outputs and a complete-enough annotation protocol support it.
- Train identical lightweight probes on frozen final latents from each model, using train labels, validation model selection, and test-only final scoring. Give probes the same capacity, label count, optimizer budget, and crop convention.
- Separately report spatial-feature probes and privileged-ROI retrieval, if present.
- Stratify by role, visibility, and temporal bin; disclose small denominators. No aggregate score should hide absent classes or excluded hard examples.

### 10.3 Dynamics in common units

Preferred target: simulator object positions and orientations recovered from validated recorded states. Validate state restoration, object mapping, coordinate frame, units, camera calibration where used, and consistency with source images. Do not assume every HDF5 state can be restored correctly without its matching environment metadata.

Fallback: independently reviewed box centers/keypoints in normalized image coordinates. This supports image-space dynamics claims only. If neither target is reliable, mark physical dynamics evaluation blocked; latent training loss alone does not satisfy the research claim.

Fit each model's frozen-latent probe on observed training latents with identical probe budgets, then apply it to predicted future latents. Evaluate common held-out episode/time/action tuples at proposed horizons of 5, 10, and 20 environment actions, subject to valid episode length and the model's supported rollout interface.

Compare predicted-state error with:

- Probe error on the actual encoded future observation, establishing the readout's own error floor.
- A persistence predictor using the current object state.
- Matched open-loop model rollouts driven by recorded actions, without future visual inputs.

Use Euclidean position error, orientation geodesic error when available, and normalized 2D error for fallback targets. Include a shuffled-action diagnostic on the same valid samples to check action sensitivity; it is not a physically validated counterfactual benchmark. Report errors by horizon and episode, with episode-level resampling. Model-specific latent MSE remains diagnostic only.

### 10.4 Resource and failure reporting

Measure training GPU-hours, peak allocated/reserved GPU memory, host RAM, storage, images/sec, teacher extraction time, human-review time, and policy latency. Use the same measurement procedure across arms.

Create a small paired failure gallery showing the same initializations across A/B/C/D, including cases where perception improves but control worsens. Categorize only what videos or simulator events support. A blinded human review can improve interpretation; automated labels remain marked as such.

## 11. Phased implementation work breakdown

### Phase 0 — audit and freeze dependencies

**Tasks**

1. Read applicable repository instructions. Inspect the source proposal and current workspace without modifying existing projects.
2. Acquire a clean upstream checkout in a new directory, record its SHA/license, and create a dedicated experiment branch where permitted.
3. Audit the actual encoder, losses, sample construction, action statistics, parameter groups, checkpoint loading/resume, task reset, success checks, and effective TC horizon.
4. Record OS/WSL, CPU/RAM/disk, Python, GPU/driver/CUDA, framework versions, and rendering capabilities. Test PyTorch CUDA separately from `nvidia-smi`.
5. Establish isolated LeWAM and teacher environments. Resolve and pin dependencies, including transitive Git repositories. Prefer environment paths in authorized writable storage.
6. Confirm dataset/model availability, revisions, and licenses. Download only the primary benchmark and assets needed for the current gate.
7. Audit the existing Physical AI project read-only and write a reuse matrix. Do not make an unrelated project cleanup part of this task.
8. Inspect actual HDF5 schema and checksums. Verify episode boundaries, frames, actions, terminal rows, and simulator metadata.

**Deliverables:** `environment_report.md`, `upstream_audit.md`, `source_reuse_matrix.md`, dependency locks, source/data manifest, initial status file.

**Gate G0:** imports work; real frames/actions are readable; one simulator reset/render succeeds on the selected runtime; immutable sources are recorded. If GPU is unavailable, allow CPU schema/unit-test development but do not claim training readiness.

### Phase 1 — unmodified P baseline

**Tasks**

1. Optionally run a small GR checkpoint smoke evaluation, clearly tagged GR.
2. Check source-HDF5 versus decompressed-frame sample equality. Default local training storage to decompressed memory mapping if disk and throughput permit.
3. Run a bounded TC training smoke; measure steady-state batch throughput, RAM/VRAM, checkpoint size, and evaluator cost.
4. Estimate the full run budget from measurements. Fix resource adaptations before the full baseline.
5. Train P seed 42 to the upstream TC schedule. Evaluate first with seed 42; complete evaluation seeds 0 and 1 for the initial reference readout if feasible.
6. Record effective episode budgets, native success, checkpoints, configs, logs, and videos. Compare with the verified paper protocol without claiming training-seed replication from evaluation seeds alone.

**Deliverables:** `baseline_P_manifest.json`, training/evaluation logs, results table, throughput estimate, checkpoint hashes, reproducibility note.

**Gate G1:** a real unmodified/adapted-and-disclosed TC model trains and evaluates with finite values and valid task outcomes. Diagnose severe deviations such as near-zero success, incorrect restored images, or invalid actions before feature training. Do not require exact paper numbers.

### Phase 2 — Q split, indexing, and annotations

**Tasks**

1. Implement immutable frame keys, split manifests, duplicate grouping, and training-only action statistics.
2. Extend data batches with IDs and masks while preserving the vanilla batch interface in disabled mode.
3. Implement the Q evaluation initialization allowlist, with an audit rejecting training/validation episode IDs.
4. Export the training inventory/review queue and freeze the initial ontology.
5. Import/generate local proposals, obtain actual human review, and record quality/coverage by split and role.
6. Implement crop metadata, the Q crop bank, transformed boxes, and visibility masks.

**Deliverables:** split and evaluation manifests, annotation schema/importer, ontology, review receipts, quality report, crop-bank manifest, alignment tests.

**Gate G2:** no train/validation/test episode overlap; stats use training rows only; all checked joins/transforms are exact; retained labels pass the declared quality gate. Missing human review blocks gold claims but not importer/unit-test implementation.

### Phase 3 — minimal grounding and reproducibility

**Tasks**

1. Implement A and B, starting with a single-role head on the final latent.
2. Add masked box/presence losses, parameter-group coverage, diagnostic gradient logging, and inference-free auxiliary heads.
3. Implement Q independent RNG streams, deterministic validation, enriched checkpoints, and epoch-boundary resume.
4. Verify vanilla disabled-mode equivalence and matched Q initialization/data/crop sequences.
5. Run one-batch overfit and the A/B short pilot on seed 7.

**Deliverables:** model/loss/config code, tests, overfit traces, paired pilot receipts, preliminary final-latent probes.

**Gate G3:** auxiliary gradients reach the final-latent path; finite base training; target losses fit verified examples; base behavior is preserved when disabled. Short-run control differences are diagnostic, not a positive-result requirement.

### Phase 4 — teacher diagnostics and C/D

**Tasks**

1. Implement a separate teacher smoke command and preprocessing/version manifest.
2. Evaluate teacher retrieval and geometry sensitivity on validation examples; inspect cases where semantic similarity ignores pose changes.
3. Build complete training-frame crop embeddings and separate validation embeddings using the frozen Q crop bank.
4. Implement the C/D projection head, cache-only training reads, and validity checks.
5. Run C/D short pilots within the bounded search budget and inspect gradient interference and final-latent probes.

**Deliverables:** teacher runtime lock, cache and extraction receipts, retrieval diagnostic, C/D configs, pilot summary, revised resource forecast.

**Gate G4:** teacher/cache and pilot stability criteria pass. If the teacher gate fails, finish A/B and a documented teacher negative diagnostic; do not mark the four-arm research definition complete.

### Phase 5 — lock and execute the controlled study

**Tasks**

1. Freeze the protocol and analysis choices with a dated receipt.
2. Preflight all 12 core run specifications for identical shared settings and expected hashes.
3. Train A/B/C/D for seeds 42, 0, 1. Run sequentially on one device unless measured resources support safe concurrency; do not assume multi-GPU infrastructure.
4. Use a predetermined balanced execution order to reduce temporal/environment drift. One default order is seed42 A/B/C/D, seed0 B/C/D/A, seed1 C/D/A/B. Do not select the next configuration using test results.
5. Validate each checkpoint and run outcome. Record failure and retry lineage. A numerical failure caused by a treatment is a result to diagnose, not an excuse to silently change its hyperparameters.
6. After configurations are fixed, run the paired test rollouts, frozen-latent probes, and physical-state diagnostics.

**Deliverables:** 12 run receipts/checkpoints, 600 default Q rollout records, held-out metric tables, failure gallery, resource accounting.

**Gate G5:** complete comparable results or explicitly documented failed arms; all published metrics trace to artifacts. Failed arms prevent a claim of complete successful A/B/C/D execution but still belong in the report.

### Phase 6 — analysis, report, and decision

**Tasks**

1. Validate receipts and compute tables/intervals reproducibly.
2. Separate P reproduction, Q held-out results, pilot diagnostics, and any optional controls.
3. Examine per-seed paired effects, final-latent probes, physical dynamics, coverage, and costs together.
4. Report alternative explanations: added supervision, pretraining, augmentation changes, label noise, probe capacity, and remaining uncertainty.
5. Write exact rerun commands, artifact checksums, environment locks, and limitations. Include negative results.
6. Decide whether to extend seeds, run a shuffled control, improve labels, proceed to Drawer Cleanup, or stop.

**Deliverables:** `FINAL_REPORT.md`, reproducible analysis inputs/code, artifact index, final implementation status.

**Gate G6:** conclusions are supported by the actual completed evidence; blocked or deferred hypotheses remain labeled.

### Phase 7 — optional follow-ups

- **More seeds:** expand Q to five training seeds if effects are promising but uncertain; freeze added seeds before launch.
- **Region distillation:** add explicitly box-conditioned C-region/D-region, testing whether localization of the teacher matters.
- **Oracle geometry:** use validated simulator labels as an upper-bound diagnostic, with separate provenance and claims.
- **Semantic stress test:** change appearance/distractors only if environment behavior remains valid. Keep it a separate benchmark; freeze variations without selecting them for favorable results.
- **Drawer Cleanup:** use the official three-view TC setup, camera-specific joins and targets, fresh protocol/compute estimates, and all companion HDF5 files. Proceed after Tool Hang yields a justified signal or a clearly stated transfer hypothesis.
- **Excavator transfer:** frozen-encoder perception/representation probes with independent video splits. Action-conditioned training remains gated on verified video/action synchronization, units, and source permissions.

## 12. Verification matrix

These tests protect scientific validity and expensive runs. Do not expand them into implementation-mirroring tests without a concrete failure mode.

| Test | Required assertion | Gate |
|---|---|---|
| Source/index checks | Hashes, shapes, RGB decoding, IDs, frame offsets, view names, and sampled source pixels agree. | G2 |
| Episode boundaries | History padding, valid actions, and future targets never cross episode boundaries. | G2 |
| Split/statistics leakage | No grouped episode overlap; fitted statistics and training cache requests use train IDs only. | G2 |
| Evaluation allowlist | Deliberately requested train/validation initializations are rejected in Q test mode. | G2 |
| Crop geometry | Known boxes transform correctly for center/corner crops; invisible targets are masked correctly. | G2 |
| Partial labels | Missing or unknown objects never become implicit background negatives. | G3 |
| Vanilla equivalence | With rich mode disabled and equal RNG state, outputs, base loss, gradients, one optimizer step, and evaluation loading match the pinned reference within declared tolerance. | G3 |
| Q pairing | Shared weights, sample order, crop choices, and step budgets match across arms for a seed. | G3 |
| Causal isolation | Perturbing forbidden future/clean-action inputs does not alter policy predictions under fixed permitted inputs/noise. | G3 |
| Loss masks/gradients | Empty/mixed-label batches remain finite; enabled losses reach intended encoder parameters; disabled heads have no effect. | G3 |
| Parameter coverage | Optimizer contains all and only intended trainable parameters, without duplicates. | G3 |
| Checkpoint compatibility | Vanilla/rich loading rules fail clearly on incompatible schemas; inference needs no teacher/annotation files. | G3 |
| Epoch resume | Interrupted-at-boundary and uninterrupted controlled runs reproduce sample/crop sequences and declared numeric outcomes. | G3 |
| Teacher/cache | Repeated inference tolerance, unit norms, dimensions, source/crop/model invalidation, atomic shard recovery, and split isolation pass. | G4 |
| Overfit | A fixed reviewed minibatch lowers auxiliary loss; base losses stay finite. | G3/G4 |
| Simulator integrity | Reset state matches the expected initialization; success checker and effective horizon are preserved. | G1/G5 |
| Dynamics probes | Units, orientation convention, valid horizons, persistence baseline, and observed-future readout floor are checked. | G5 |
| Reporting | Recompute success from raw rollouts; reject duplicates, missing denominators, mixed protocols, and synthetic benchmark receipts. | G6 |

Use CPU synthetic fixtures for joins, masks, schema, and checkpoint logic. GPU/model and simulator integration tests require real supported runtimes and are reported separately. A skipped integration test is not a passing result.

## 13. Resource budget and scheduling

### Default experiment inventory

| Work | Training fits | Schedule | Rollouts |
|---|---:|---|---:|
| P initial reference | 1 | Full upstream TC schedule | 50 initially; 150 across three evaluation seeds |
| Q pilots | At most 6 | At most 10 epochs each | At most 120 validation rollouts total |
| Q final A/B/C/D | 12 | 120 epochs each unless a common revised schedule is frozen | 600 test rollouts |
| Optional extra P training seeds | 2 | Same P schedule | Up to 300 additional rollouts across three evaluation seeds each |
| Optional Q expansion to five seeds | 8 additional | Same Q schedule | 400 additional test rollouts |
| Optional GR smoke / controls | Separately specified | Bounded independently | Separately specified |

The default full package therefore contains 13 full training fits plus up to six short pilots, and up to 870 P/Q/validation rollouts before optional work. P and Q have different training populations; summing their epochs is not a meaningful compute estimate.

Match **data exposure, optimizer steps, shared initialization, and schedule** across Q arms. Do not describe them as equal-FLOP experiments: heads add work and the teacher has an offline cost. Report wall-clock/GPU-hour overhead separately. A compute-matched experiment would be a separate design.

### Measurement-based time estimate

After warming up a short run, measure at least 100 steady-state updates if practical, plus one validation/evaluation block. Record hardware utilization and data-loader bottlenecks. Estimate:

```text
training_time = actual_updates * median_update_seconds
              + validation_epochs * measured_validation_seconds
              + checkpoint_and_startup_overhead

teacher_time = number_of_cache_entries / measured_entries_per_second
evaluation_time = number_of_rollouts * measured_mean_rollout_seconds
```

Provide low/central/high estimates using observed variability and a stated contingency margin. No fixed GPU-hour or dollar promise is justified before these measurements. If GPU access remains blocked, report a blocked runtime gate and continue CPU-validatable implementation only.

### Storage and memory

The upstream data guide estimates about 5 GB for Tool Hang HDF5 and 14.4 GB for a decoded scene-camera copy. Verify actual release bytes. Use memory mapping initially on the observed RAM budget; tune workers/prefetch from measured peak memory rather than assuming full-RAM loading is safe.

Teacher vector storage is approximately:

```text
entries * 768 * 4 bytes
```

At roughly 96,000 frames and K=4, an upper bound covering every dataset frame is about 1.18 GB of float32 vectors, excluding indices and other artifacts. The training-only cache will be smaller according to frame counts, not merely episode percentages. Compute does scale with the number of extracted crops, so benchmark it before processing the full bank.

Measure checkpoint bytes early; multiply by planned retained checkpoints and optimizer state. Keep best, latest, and resumable state per run, plus only explicitly selected milestones. Plan a provisional 100 GB working reservation, then revise from actual measurements; this is not an enforced storage guarantee.

Keep detailed scalar receipts for every rollout but only a predetermined sample of videos plus selected failures. Any cleanup must preserve source data, manifests, final checkpoints, and evidence needed to reproduce results; never silently delete user-owned artifacts.

## 14. Proposed CLI and configuration contract

The following commands are **interfaces to implement**, not commands claimed to exist today. Each must provide `--help`, validate configuration and paths, return nonzero on failed gates, and write a machine-readable receipt. Resource-launching commands should support a dry run that prints resolved inputs and expected work without loading large models.

```bash
python scripts/rich/audit.py --config experiments/rich_supervision/protocol.yaml
python scripts/rich/inspect_data.py --dataset "$STABLEWM_HOME/datasets/toolhang.h5"
python scripts/rich/make_splits.py --protocol Q --config experiments/rich_supervision/protocol.yaml
python scripts/rich/prepare_annotations.py --mode review-queue --split train --no-paid-inference
python scripts/rich/validate_annotations.py --config experiments/rich_supervision/protocol.yaml --strict
python scripts/rich/build_crop_bank.py --config experiments/rich_supervision/protocol.yaml
python scripts/rich/precompute_teacher.py --split train --config experiments/rich_supervision/protocol.yaml
python scripts/rich/train.py --protocol Q --arm B --seed 7 --stage pilot
python scripts/rich/train.py --protocol Q --arm A --seed 42 --stage final --dry-run
python scripts/rich/evaluate.py --run-id RUN_ID --manifest TEST_MANIFEST
python scripts/rich/probe.py --runs RUN_INDEX --config experiments/rich_supervision/protocol.yaml
python scripts/rich/report.py --runs RUN_INDEX --out experiments/rich_supervision/FINAL_REPORT.md
```

Wrappers must resolve a documented default configuration or accept its path explicitly. They should call shared upstream functions where possible, not maintain an independent copy of the whole trainer. P should remain runnable through the original entrypoints.

Illustrative upstream baseline commands, to revalidate against the pinned checkout and actual environment:

```bash
python scripts/train_lewam.py --config-name tc \
  dataset_path="$STABLEWM_HOME/datasets/toolhang.h5" \
  run_name=P_tc_toolhang_seed42 seed=42 \
  data.source=decomp data.load_in_ram=false

python scripts/eval_lewam.py --config-name toolhang \
  policy=P_tc_toolhang_seed42 seed=42 \
  eval.mode=lewam_policy eval.full_traj=true eval.task_only=true
```

The decoded frame cache must exist before the first command. These are implementation-stage commands, not evidence of execution.

Proposed protocol skeleton:

```yaml
schema_version: 1
status: draft_until_G4
protocol: Q
task: toolhang_tc
views: [pixels]
upstream_sha: REQUIRED
dataset_sha256: REQUIRED
split:
  seed: 20261018
  counts: {train: 120, validation: 30, test: 50}
  manifest: REQUIRED
  fit_statistics_on: train
augmentation:
  mode: finite_crop_bank
  image_size: 224
  crop_size: 202
  bank_size: 4
  include_center: true
  manifest: REQUIRED
teacher:
  model: google/embeddinggemma-2
  revision: REQUIRED
  target: exact_whole_observation_crop
  dimension: 768
  storage_dtype: float32
  frozen: true
  online_training_inference: false
training:
  seeds: [42, 0, 1]
  epochs: 120
  batch_size: 64
  checkpoint_metric: validation_action_loss
  resume_scope: epoch_boundary
  shared_initialization_manifest: REQUIRED
  resolved_upstream_config: REQUIRED
auxiliary:
  architecture: final_latent_fixed_role
  active_roles: REQUIRED_AFTER_INVENTORY
  weights: REQUIRED_AFTER_PILOT
evaluation:
  manifest: REQUIRED
  unique_initializations: 50
  rollout_repeats: 1
  rng_seed_by_training_seed: {42: 10042, 0: 10000, 1: 10001}
  primary_contrast: D_minus_A
  practical_improvement_pp: 5
budget:
  paid_inference: false
  cloud_jobs: false
  pilot_max_fits: 6
  pilot_max_epochs: 10
  pilot_max_rollouts_total: 120
```

The final config must expand every upstream setting and serialize actual numeric weights. `REQUIRED` placeholders are deliberate fail-fast values, never defaults to guess during a final run.

### Result receipt minimum fields

```text
schema_version, run_id, status, synthetic, protocol, arm,
code_sha, environment_hash, dataset_hash, split_hash,
annotation_hash_or_null, crop_bank_hash, teacher_hash_or_null,
train_seed, initialization_hash, resolved_config_hash,
planned_steps, completed_steps, checkpoint_hash,
evaluation_manifest_hash, rollout_receipt_paths,
metric_name, numerator, denominator, value, units,
runtime_seconds, peak_memory, artifact_paths, failure_reason_or_null
```

Metric aggregation should preserve raw denominators and avoid mixing per-frame, per-object, per-episode, and per-seed units. Timing and resource receipts record the measurement method.

## 15. Risks, mitigations, and decision rules

| Risk | Response |
|---|---|
| CUDA or rendering unavailable | Complete CPU-safe implementation; move runtime work only to an explicitly selected accessible environment. |
| Baseline cannot reproduce plausible behavior | Audit restored states, actions, precision, views, task budget, and config before interpreting auxiliary effects. |
| No usable local annotations | Use the importer/manual queue; block human-gold claims until real review occurs. |
| Boxes drift under augmentation | Enforce crop metadata, transformed-coordinate tests, and visible-fraction masks. |
| Spatial-head improvement bypasses policy latent | Default to final-latent heads and require common final-latent probes. |
| Semantics suppresses precise geometry | Inspect geometry probes, gradient interference, and control failures; lower weight only during the pilot. |
| Sparse/partial labels bias training | Preserve base sampling, mask unknowns, report effective coverage, and expand label collection. |
| Fixed slots cannot represent the scene | Narrow to a valid unique role or explicitly implement assignment; version the architecture. |
| Hidden held-out leakage | Enforce train-only statistics/cache access and an evaluation initialization allowlist. |
| Three-seed uncertainty is large | Report per-seed effects and paired uncertainty; consider predeclared expansion rather than overclaiming. |
| Teacher retrieval is trivial on a tiny ontology | Add meaningful negatives and geometry sensitivity diagnostics; do not treat perfect toy retrieval as control evidence. |
| Resume or extra heads change randomness | Independent streams, shared-state hashes, deterministic schedules, and boundary-resume tests. |
| Training/data costs exceed forecast | Re-estimate from pilot measurements; revise the common design before locking final runs. |

Interpretation rules:

- **B improves perception only:** grounding is learnable; control benefit is unproven. Examine final-latent content, precision, and policy failures.
- **C improves cosine only:** alignment succeeded; semantic utility for control remains unproven.
- **D improves success but not physical dynamics:** report a policy improvement; do not claim the full world-model hypothesis succeeded.
- **D improves paired success and physical dynamics:** strongest motivation for replication and a second benchmark; report uncertainty and extra resources.
- **All arms regress:** inspect noisy supervision and gradient conflict; preserve the negative result before proposing a revised study.
- **Teacher gate fails but B works:** finish a grounding result and explicitly defer the semantic study.
- **Observed gain exceeds 5 pp but uncertainty includes harm:** promising and inconclusive; more seeds may be justified.
- **Intervals exclude the chosen useful effect with adequate evidence:** do not expand by default; assess whether annotation or architectural changes have a specific new rationale.

Do not use a nonsignificant result as proof of no effect. Do not make a power claim without a separate calculation based on a specified effect, variability, and design.

## 16. Report outline and definition of done

`FINAL_REPORT.md` must contain:

1. Research question, completed scope, and explicit uncompleted work.
2. P versus Q protocols, source revisions, data provenance, and environment.
3. Baseline reproduction with TC/GR and training/evaluation seeds distinguished.
4. Split design, train-only normalization, annotation quality/coverage, and human-review budget.
5. Architecture, final-latent supervision, crop-bank design, teacher diagnostics, and matched settings.
6. A/B/C/D task success and paired effects, including per-training-seed outcomes and uncertainty limitations.
7. Representation and physical dynamics metrics, probe error floors, and failure gallery.
8. Training/teacher/annotation/inference resources and any paid receipts.
9. Negative results, confounds, and limits of within-task held-out initialization evaluation.
10. Reproduction commands, artifact index, checksums, and next decision.

Completion checklist:

- [ ] G0 environment/data/source audit completed with evidence.
- [ ] G1 TC baseline trained and evaluated; GR results kept separate.
- [ ] G2 exact joins, episode split, training-only statistics, test allowlist, and real label-quality audit completed.
- [ ] Crop-aware auxiliary targets and cache identities verified.
- [ ] G3 disabled-mode compatibility, gradient flow, parameter coverage, and boundary-resume tests pass.
- [ ] G4 teacher diagnostics/cache and C/D stability pass, or their blockers are explicitly reported.
- [ ] Final experiment and analysis protocol locked before test inspection.
- [ ] G5 all required runs and evaluations have artifact-backed status, including failures.
- [ ] Common-space dynamics and final-latent probes completed, or the associated claims withheld.
- [ ] G6 report is reproducible and includes costs, uncertainty, and negative results.
- [ ] Status file accurately distinguishes implemented, validated, blocked, deferred, and not started work.

**First implementation milestone:** a working pinned TC baseline, exact split/crop/annotation plumbing, and a tested minimal final-latent grounding head with an A/B pilot. The full four-arm study follows only after the relevant quality and runtime gates pass.
