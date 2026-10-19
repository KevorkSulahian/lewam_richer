# Three-seed reference comparison

Across three **evaluation seeds**, our fixed vanilla checkpoint achieved
**78.0 ± 2.0%**, versus
**55.3 ± 10.1%** for the pinned released TC checkpoint.
These are means ± sample SD, each over three 50-episode evaluation draws of one trained model.

![Per-seed success and paired differences](figures/reference_three_seeds.png)

| Evaluation seed | Released authors' TC | Our vanilla TC | Difference |
|---|---:|---:|---:|
| 42 | 33/50 (66%) | 39/50 (78%) | +12 pp |
| 0 | 27/50 (54%) | 40/50 (80%) | +26 pp |
| 1 | 23/50 (46%) | 38/50 (76%) | +30 pp |

The checkpoints use identical saved architectures and action-normalization configurations.
Both use the same dataset bytes, native evaluator, scene camera, task success predicate,
per-episode budgets and L40S/96 GiB runtime. All six evaluations completed;
the four additional runs did not retrain either model or repeat valid failed episodes.

This comparison supports a difference between these **two fixed checkpoints in our runtime**.
It does not establish an improved LeWAM training method, three-training-seed reproducibility,
or a richer-supervision gain. The P training/evaluation episode pool is shared, and evaluation
draws can overlap. Q is a separate experiment with a fresh initialization and whole-episode holdout.

The paper reports Tool Hang TC **80.0 ± 3.5%** over three evaluation seeds
([Table 11](https://arxiv.org/html/2610.12818v1#Sx3.SS6)). The released checkpoint did not reproduce
that mean in this runtime. The cause is unresolved. Dataset metadata names robosuite 1.4.1;
both of our evaluations use the pinned upstream stack with robosuite 1.5.1. The public release
contains weights and model configuration, but no full training receipt linking its fit to Table 11.
Do not attribute the gap to a specific cause without further evidence.

## Evidence and inference

- [Machine-readable results](evidence/modal/p-three-seeds-20261019-v1/three_seed_results.json).
- [Post-run sampler/configuration pairing audit](evidence/modal/p-three-seeds-20261019-v1/pairing_audit.json).
- [Four new native evaluations](evidence/modal/p-three-seeds-20261019-v1/seed_comparison/summary.json).
- [Seed-42 comparison and inference videos](INFERENCE_COMPARISON.md).
- [Pinned release](https://huggingface.co/LeWAM/lewam-toolhang-tc/tree/2bbc3ab88e3ce5cec0e2479735ec24fedf130853).
- [Original trained baseline](BASELINE_REPORT.md), [Q data pipeline](Q_PIPELINE_REPORT.md).

Original inference videos remain on `lewam-rich-supervision-storage` under each outcome's
`evaluation_dir`. Checkpoint/data/source hashes and native commands are preserved with every result.
