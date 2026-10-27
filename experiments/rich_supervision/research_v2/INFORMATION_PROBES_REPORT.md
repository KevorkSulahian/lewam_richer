# Local information probes — measured

**2026-10-28 correction:** this preserved v1 cache assigned geometry and physical
stage from **t−1**, while its geometry “previous” baseline came from **t**.
Consequently the geometry/stage numbers below must not be interpreted as correctly
aligned current-state probes or a causal geometry-persistence comparison.
Action targets/features are unaffected, but corrective-trace windows include
frozen-policy prefixes before takeover. See [the timing and subgroup audit](ACTION_TRANSITION_REPORT.md).
The cache producer is repaired and versioned v2. A separate fit/development-only
[corrected-label analysis](CORRECTED_LABEL_EVIDENCE_REPORT.md) now supersedes the
misaligned interpretation; no full cache rebuild or audit rescore was performed.
Historical arrays and scores below are retained unchanged.

**Status: feature extraction and readout probes complete. No policy fit, scored rollout or paid cloud job.**
The separate component-wise gradient analysis remains unmeasured. These results do not establish task-success improvement, causal bottlenecks or universal unlearnability.

## Protocol and integrity

The frozen Square source was run locally on **3,720 causal windows**: 12 starts from each of 120 original TRAIN demonstrations and each of all 190 successful progress corrections. The population contains 1,440 ordinary and 2,280 corrective rows and includes the 59 progress-only successes excluded from the earlier fit. Source-grouped partitions contain 2,220 fit, 732 development and 768 audit rows.

Features come from the current history image: ResNet trunk summaries, keypoint maps and coordinates, projected latent and the current history token from four transformer blocks at the last fixed-noise deployment solver invocation. Saved simulator state is included only as a privileged diagnostic. Geometry/orientation and raw corrective actions use linear ridge and nonlinear readouts. Four-stage native task classification uses separately fitted linear/nonlinear softmax readouts with development-only temperature calibration. Scaling and fitting use fit episodes; model/regularization/calibration selection uses development episodes; audit episodes were then scored once. All 11 representations were evaluated against each target.

Extraction took **1,911.7 seconds** on the local RTX 4090 Laptop GPU and peaked at about **4.00 GB RSS**. Every native loader window was checked for causal image/history/action/future-mask alignment. Checkpoint, dataset, trace, split, preprocessing and code hashes are bound to the caches. Source weights were unchanged; there were **zero optimizer updates, simulator actions, scored rollouts and cloud jobs**. Ordinary images use the local renderer, not historical pixel parity. All groups may have been seen during source pretraining.

Evidence outside Git: `artifacts/research_v2/information_cache_output_v1/`, the three `*_probes_v1.json` files and `information_report_v1/`. The cache summary SHA-bound geometry/stage/action arrays are `6b25b2cf…b804`, `0bfba401…6a77` and `6a543f2e…7b15`, respectively.

## Main measurements

Geometry/action values are normalized per-episode MSE (lower is better). The persistence baseline is the actual previous state's geometry or previous raw action, with zero initial action. It is unusually strong because adjacent states/actions are smooth.

| Feature | Geometry ridge | Geometry nonlinear | Corrective-action ridge | Corrective-action nonlinear |
|---|---:|---:|---:|---:|
| Keypoint maps | **0.1644** | 0.2156 | 0.5231 | 0.5534 |
| Keypoint spatial mean | 0.3934 | 0.2519 | 0.6225 | 0.6249 |
| Pre-projector coordinates | 0.2560 | **0.1854** | 0.4993 | 0.5724 |
| Projected latent | 0.2028 | 0.2162 | 0.4601 | 0.5580 |
| Transformer 0 | 0.1973 | 0.2266 | **0.4269** | 0.5906 |
| Transformer 1 | 0.2064 | 0.2357 | 0.4286 | 0.5996 |
| Transformer 2 | 0.2052 | 0.2299 | 0.4401 | 0.5848 |
| Transformer 3 | 0.2020 | 0.2151 | 0.4492 | 0.6007 |
| Trunk 2×2 grid | 0.1676 | 0.2435 | 0.5308 | 0.6080 |
| Trunk spatial mean | 0.2054 | 0.2320 | 0.5174 | 0.7373 |
| Privileged state (diagnostic) | 0.1747 | 0.0482 | 0.3589 | **0.3119** |
| **Mean baseline** | 1.0161 | 1.0161 | 1.0199 | 1.0199 |
| **Persistence baseline** | **0.0044** | **0.0044** | **0.1486** | **0.1486** |

The best visual geometry readouts retain spatial maps/grids, but every learned readout is far behind persistence for next-state geometry. Corrective actions are partially readable from visual representations—ridge beats the mean baseline with episode-clustered intervals above zero—but even privileged state is behind previous-action persistence. Transformer-0 ridge is the best visual corrective-action readout in this cache; later blocks do not improve on it. This identifies action-target unpredictability beyond slow temporal continuity as the strongest measured diagnostic candidate, not proof of a representation defect or of a useful training remedy.

Task-stage audit support is 429 ungrasped, 93 grasped, 208 raised and 38 on-peg rows. The fit-prior baseline has accuracy 0.5586 and macro-F1 0.1792.

| Feature | Linear accuracy | Linear macro-F1 | Nonlinear accuracy | Nonlinear macro-F1 |
|---|---:|---:|---:|---:|
| Keypoint maps | 0.9219 | 0.8911 | **0.9388** | **0.9138** |
| Keypoint spatial mean | 0.8841 | 0.8194 | 0.9062 | 0.8634 |
| Pre-projector coordinates | 0.9089 | 0.8353 | 0.9323 | 0.8957 |
| Projected latent | 0.9141 | 0.8423 | 0.9167 | 0.8655 |
| Transformer 0 | 0.9284 | 0.8788 | 0.9297 | 0.8948 |
| Transformer 1 | 0.9258 | 0.8727 | 0.9271 | 0.8905 |
| Transformer 2 | 0.9284 | 0.8764 | 0.9362 | 0.9045 |
| Transformer 3 | **0.9375** | 0.8998 | 0.9336 | 0.8988 |
| Trunk 2×2 grid | 0.9258 | **0.9002** | 0.9310 | 0.9041 |
| Trunk spatial mean | 0.9141 | 0.8873 | 0.9128 | 0.8848 |
| Privileged state (diagnostic) | 0.9453 | 0.9168 | 0.9648 | 0.9466 |

Stage information is therefore broadly available across the visual trunk, keypoints, latent and transformer. Retaining keypoint maps or a spatial grid is more useful than keypoint spatial averaging for the measured stage readout. This does not justify a new architecture by itself: audit scores were not used to select a policy variant, and probe gains over the mean/prior do not demonstrate control gains over ordinary training or the frozen reference.

## What remains pending

No matched ordinary/rich model has been trained or evaluated. Data-label quality, the component-wise ordinary/corrective gradient comparison, targeted architecture/supervision changes, multi-seed fresh confirmation and Tool Hang replication remain pending. Any next policy comparison needs a development-selected, separately bounded contract; this audit is not a launch decision.
