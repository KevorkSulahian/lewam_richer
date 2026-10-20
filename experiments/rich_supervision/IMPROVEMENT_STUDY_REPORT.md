# Three improvement experiments · completed comparison

**Best new candidate: 16/20. Fresh frozen: 13/20; retained frozen replay: 16/20. No new candidate exceeded the retained frozen score; a robust gain is not established.** These are exploratory measurements on repeatedly used familiar validation starts.

| Policy | Native complete-task success | Paired change versus fresh frozen | Net vs retained 16/20 context |
|---|---:|---|---:|
| Frozen P | 13/20 (65%) | Reference | -3 |
| Previous supervised | 16/20 (80%) | +5 gained / −2 lost | +0 |
| Blend · 25% supervised | 16/20 (80%) | +4 gained / −1 lost | +0 |
| Blend · 50% supervised | 14/20 (70%) | +4 gained / −3 lost | -2 |
| Blend · 75% supervised | 15/20 (75%) | +5 gained / −3 lost | -1 |
| Matched recipe control | 15/20 (75%) | +4 gained / −2 lost | -1 |
| Action-preserving fit | 15/20 (75%) | +4 gained / −2 lost | -1 |
| Action + task supervision | 12/20 (60%) | +4 gained / −5 lost | -4 |

The last column is a post-hoc sensitivity check against the retained frozen replay, not an additional run or a replacement primary reference.

![Measured outcomes on every shared start](figures/improvements_all_results.png)

The frozen and previous-supervised references were evaluated freshly before the candidates. Blends use 25%, 50%, or 75% of the previous supervised weights and the complementary frozen weights. Only floating parameters were interpolated; buffers had to match exactly. Architecture and action normalization remain unchanged. No blend fraction or training epoch was added after viewing scores.

![Paired changes and reconstructed failure stages](figures/improvements_all_paired_stages.png)

All three new fits started from the completed **13-hour P checkpoint**, with the same learned tool-box head, seed-7 batches/crops/noise, preserved action normalization and fixed five-epoch endpoint. They did not start from scratch or continue the old supervised endpoint. Each completed **1,024 policy updates and 1,280 head updates**. All frozen buffers and forbidden parameters stayed exact; strict native reload passed for each checkpoint.

Recipe is the matched supervised control. Anchored adds a weight-1 frozen-P flow-velocity penalty on 16 training histories per update. Task adds a coefficient-0.1 geometry/contact/assembly/hanging head; the other arms learn the same head on detached features. The auxiliary encoder-gradient contribution stays within 10% of the native base gradient before the independent anchor term and gradient clipping. This bounds raw auxiliary gradients, not Adam displacement.

| Fixed final fit | Full decoded action drift (normalized RMS) ↓ | Relative translation MAE (cm) ↓ | Tool-box IoU ↑ |
|---|---:|---:|---:|
| Matched recipe control | 0.01201 | 1.26 | 0.751 |
| Action-preserving fit | 0.00841 | 1.26 | 0.753 |
| Action + task supervision | 0.00843 | 1.26 | 0.751 |

![Measured validation learning](figures/improvements_all_learning.png)

Action anchoring reduced measured full-decoder drift by **30.0%** versus the matched recipe. Translation errors for the anchored and task-supervised fits both round to **1.26 cm**; extra task gradients did not yield a clear improvement in that diagnostic.

Action drift compares complete native action-decoder outputs on sixteen fixed validation histories with identical noise. It is distinct from the training flow-velocity surrogate. Prediction losses and smaller drift are mechanism checks, not task-success substitutes.

![Task-label support](figures/improvements_all_label_coverage.png)

Task targets use **2,385 training and 299 validation rows** from the existing center-crop cache. Geometry is relative to the stand/frame; translations use 0.1 m scaling, rotations use axis vectors and two rotation columns. The four active binary targets are bilateral-finger contacts, assembly, and hanging. Hanging has only **10 positive training rows**, so its learning evidence is limited.

The first label gate stopped before any fit because three-frame persistent success had only **one** positive training row. A documented CPU-only repair reused the exact saved label bytes and excluded only this unsupported channel from loss/learning metrics in all arms. Raw persistence labels/counts remain diagnostic; its unused head output is not interpreted. No support threshold was lowered and no new simulator rollout or target value was added. Every future state stayed within its demonstration. Class weights use train counts only. No test labels were generated; oracle targets are never policy inputs. Existing simulator alignment is reused with the documented dataset robosuite-1.4.1 versus reconstruction-1.5.1 mismatch.

## Actual inference

The local [interactive comparison](http://127.0.0.1:4179/) contains **all 160 recordings**, with policy selectors, twenty-start selection, paired outcome filters, synchronized play/pause, speed and seeking. It requires the local viewer server. Persistent viewer storage is `lewam-rich-supervision-storage:/artifacts/three_improvements/improve-three-20261020-v1/viewer_all/`.

The previews below are **outcome-selected diagnostic examples** against the highest-scoring candidate; ties use the fixed candidate order. They are not representative estimates. Playback is 8×, sampled at 3 fps. Every clip is trimmed to its actual executed-action count; shorter attempts hold their final frame.

**Start 2 · episode_00025 · frozen versus Blend · 25% supervised**

![Recorded simulator inference](figures/improvements_all_inference_1.gif)

**Start 12 · episode_00118 · frozen versus Blend · 25% supervised**

![Recorded simulator inference](figures/improvements_all_inference_11.gif)

**All three new fits · start 2 · episode_00025**

Left to right: frozen, recipe control, action-preserving, task-supervised. This is the first shared start whose outcomes differ across these four policies (or the first start if none differ), an outcome-selected diagnostic example.

![Actual inference from all three new fits](figures/improvements_all_fits_start_1.gif)

## What we can conclude

The table measures native full-task completion on the same twenty starts, with policy seed 70007, matching per-start budgets, initial images/states, source code, action units and backend settings. The independent audit checks numeric traces, termination masks, reconstructed stages and native text scores. Contacts are reconstructed proxies; native task flags determine success.

The native policy shares a flow-noise generator across starts. Different stopping/replanning behavior can change later noise assignment; paired gains/losses describe the observed attempts, without isolating a per-start causal effect.

The original P checkpoint had already seen the full demonstration pool. The fifty-start test remains sealed, but this source model is not an unseen-data baseline. These twenty starts have also been inspected repeatedly; selecting a winner here needs independent confirmation before a performance claim. One fit seed and twenty starts do not establish statistical significance. Historical frozen 13/20 versus 16/20, and previous-supervised 12/20 versus 16/20, remain retained and unexplained. Current endpoint repeats do not establish global determinism.

![Observed frozen replay variation](figures/improvements_all_variation.png)

The fresh frozen replay matches all twenty original 13/20 native videos byte for byte. Against the retained 16/20 replay, all 400 recorded initial fields match, but the first post-step state differs by 2.22 × 10⁻¹⁶; actions first differ at global index 125. This narrows where the traces separate, without establishing the cause. Existing CPU-model receipts say unknown. A candidate beating the fresh 13/20 reference therefore remains an exploratory result against an unstable evaluation context.

## Evidence and compute

- [Frozen scope and bounds](IMPROVEMENT_STUDY_RUN.md).
- [Independent comparison and checkpoint/trace hashes](evidence/modal/improve-three-20261020-v1/improvements/comparison_all.json).
- [Checkpoint registry](evidence/modal/improve-three-20261020-v1/improvements/checkpoints.json).
- Source snapshots, raw traces, task labels, checkpoints and original videos persist on the dedicated project Volume; bulky artifacts are excluded from Git.
- Measured function runtime gives a **$3.715 resource proxy** for completed calls at this milestone, not an invoice; build/startup/storage/egress are excluded. RLM resources and ledgers were untouched.

Report/viewer artifact readback, rendered checks and shutdown evidence are recorded separately in the final artifact-verification receipt.
