# Three improvement experiments · blend milestone

**Best new candidate: 16/20. Fresh frozen: 13/20; retained frozen replay: 16/20. No new candidate exceeded the retained frozen score; a robust gain is not established.** These are exploratory measurements on repeatedly used familiar validation starts.

| Policy | Native complete-task success | Paired change versus fresh frozen | Net vs retained 16/20 context |
|---|---:|---|---:|
| Frozen P | 13/20 (65%) | Reference | -3 |
| Previous supervised | 16/20 (80%) | +5 gained / −2 lost | +0 |
| Blend · 25% supervised | 16/20 (80%) | +4 gained / −1 lost | +0 |
| Blend · 50% supervised | 14/20 (70%) | +4 gained / −3 lost | -2 |
| Blend · 75% supervised | 15/20 (75%) | +5 gained / −3 lost | -1 |

The last column is a post-hoc sensitivity check against the retained frozen replay, not an additional run or a replacement primary reference.

![Measured outcomes on every shared start](figures/improvements_blends_results.png)

The frozen and previous-supervised references were evaluated freshly before the candidates. Blends use 25%, 50%, or 75% of the previous supervised weights and the complementary frozen weights. Only floating parameters were interpolated; buffers had to match exactly. Architecture and action normalization remain unchanged. No blend fraction or training epoch was added after viewing scores.

![Paired changes and reconstructed failure stages](figures/improvements_blends_paired_stages.png)

The action-preserving and task-specific training arms are pending. Their results are not included in this blend-only milestone.

## Actual inference

The local [interactive comparison](http://127.0.0.1:4180/) contains **all 100 recordings**, with policy selectors, twenty-start selection, paired outcome filters, synchronized play/pause, speed and seeking. It requires the local viewer server. Persistent viewer storage is `lewam-rich-supervision-storage:/artifacts/three_improvements/improve-three-20261020-v1/viewer_blends/`.

The previews below are **outcome-selected diagnostic examples** against the highest-scoring candidate; ties use the fixed candidate order. They are not representative estimates. Playback is 8×, sampled at 3 fps. Every clip is trimmed to its actual executed-action count; shorter attempts hold their final frame.

**Start 2 · episode_00025 · frozen versus Blend · 25% supervised**

![Recorded simulator inference](figures/improvements_blends_inference_1.gif)

**Start 12 · episode_00118 · frozen versus Blend · 25% supervised**

![Recorded simulator inference](figures/improvements_blends_inference_11.gif)

## What we can conclude

The table measures native full-task completion on the same twenty starts, with policy seed 70007, matching per-start budgets, initial images/states, source code, action units and backend settings. The independent audit checks numeric traces, termination masks, reconstructed stages and native text scores. Contacts are reconstructed proxies; native task flags determine success.

The original P checkpoint had already seen the full demonstration pool. The fifty-start test remains sealed, but this source model is not an unseen-data baseline. These twenty starts have also been inspected repeatedly; selecting a winner here needs independent confirmation before a performance claim. One fit seed and twenty starts do not establish statistical significance. Historical frozen 13/20 versus 16/20, and previous-supervised 12/20 versus 16/20, remain retained and unexplained. Current endpoint repeats do not establish global determinism.

![Observed frozen replay variation](figures/improvements_blends_variation.png)

The fresh frozen replay matches all twenty original 13/20 native videos byte for byte. Against the retained 16/20 replay, all 400 recorded initial fields match, but the first post-step state differs by 2.22 × 10⁻¹⁶; actions first differ at global index 125. This narrows where the traces separate, without establishing the cause. Existing CPU-model receipts say unknown. A candidate beating the fresh 13/20 reference therefore remains an exploratory result against an unstable evaluation context.

## Evidence and compute

- [Frozen scope and bounds](IMPROVEMENT_STUDY_RUN.md).
- [Independent comparison and checkpoint/trace hashes](evidence/modal/improve-three-20261020-v1/improvements/comparison_blends.json).
- [Checkpoint registry](evidence/modal/improve-three-20261020-v1/improvements/checkpoints.json).
- Source snapshots, raw traces, task labels, checkpoints and original videos persist on the dedicated project Volume; bulky artifacts are excluded from Git.
- Measured function runtime gives a **$2.022 resource proxy** for completed calls at this milestone, not an invoice; build/startup/storage/egress are excluded. RLM resources and ledgers were untouched.

Report/viewer artifact readback, rendered checks and shutdown evidence are recorded separately in the final artifact-verification receipt.
