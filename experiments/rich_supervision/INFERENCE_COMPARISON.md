# Released LeWAM TC and our reproduction: inference comparison

The authors publish a task-completion checkpoint, **[LeWAM/lewam-toolhang-tc](https://huggingface.co/LeWAM/lewam-toolhang-tc)**.
Our earlier chat claim that only goal-reaching weights were available was incorrect: the separate `-tc` release was missed.

| Tool Hang TC | Success | Evidence scope |
|---|---:|---|
| Paper, Table 11 | 80.0 ± 3.5% | Reported mean ± SD over three evaluation seeds, 50 episodes each |
| Released authors' TC, evaluated here | 66% (33/50) | Measured, evaluation seed 42 |
| Our vanilla TC, trained from scratch | 78% (39/50) | Measured, training/evaluation seed 42 |
| Richer-supervision model | Pending | Not trained or evaluated |

![Matched checkpoint results](figures/checkpoint_comparison.png)

The local difference is **+12 percentage points** (ours minus authors).
Both checkpoints used the same pinned evaluator, dataset bytes, 50 episode starts, scene camera,
native task success predicate, per-episode budgets, L40S GPU, and 96 GiB host RAM.
Their saved model configurations, including action normalization, are identical.
The weights are distinct. One evaluation seed does not establish superiority or equivalence.
These are evaluations on the released episode pool, not an episode-held-out generalization test.
The released checkpoint scored -14 percentage points relative to the paper's
80% three-seed mean in this runtime. We have not established the cause of that difference.
Both local evaluations use robosuite 1.5.1; the dataset metadata names 1.4.1.
The matched local comparison is valid for this runtime, but it does not establish exact reproduction
of the authors' environment or paper result. The authors' evaluation command took
13.19 minutes, including simulation and video export.

## Watch actual policy inference

The [local inference viewer](http://127.0.0.1:4173/) contains all **100 rollouts**,
with paired playback, seeking, episode selection and outcome filters. Serve the artifact directory
over HTTP with `python -m http.server 4173 --bind 127.0.0.1 --directory /home/hero/lewam_richer/artifacts/inference_comparison`.
Persistent copy: Modal Volume `lewam-rich-supervision-storage`, `/artifacts/inference_comparison/authors-tc-seed42-20261019-v2/`.
Videos and the HTML viewer are kept outside Git; selected contact sheets and small GIFs are included here.

Each inference cycle uses two scene observations → shared ResNet-18 encoder → flow policy
(eight integration steps) → ten-action chunk → execute five actions → observe again.
The TC policy receives **no goal image**. Native videos also show dataset and goal reference panels;
the viewer defaults to the cropped agent camera to avoid confusing those references with policy inputs.
This evaluation executes the policy directly; it does not use the goal-reaching planner.
Video timestamps and evaluation wall time are not model-only inference latency measurements.

### Both succeed: episode 11

Authors on the left; ours on the right. **8× recorded video playback**; no interpolation. The preview stops at the shorter recording; full videos are in the viewer.

![Paired inference](figures/inference_pair_0.gif)

### Authors only: episode 15

Authors on the left; ours on the right. **8× recorded video playback**; no interpolation. The preview stops at the shorter recording; full videos are in the viewer.

![Paired inference](figures/inference_pair_2.gif)

## Deterministically selected examples

The first evaluation index in each nonempty outcome group is shown below. These are illustrative examples; the success rates use all 50 episodes.

![Both succeed: episode 11](figures/inference_case_0.png)

![Authors only: episode 15](figures/inference_case_1.png)

![Ours only: episode 41](figures/inference_case_2.png)

![Both fail: episode 32](figures/inference_case_3.png)

## Evidence and reproducibility

- [Author evaluation outcome](evidence/modal/authors-tc-seed42-20261019-v2/author_eval/outcome.json), [commands and timing](evidence/modal/authors-tc-seed42-20261019-v2/author_eval/tc_evaluation_command.json).
- [Exact episode selection](evidence/modal/authors-tc-seed42-20261019-v2/author_eval/episode_selection.json), [release/config comparison](evidence/modal/authors-tc-seed42-20261019-v2/author_eval/release_manifest.json).
- [Our original baseline](BASELINE_REPORT.md); no training was repeated for this comparison.
- [Checkpoint discovery evidence](evidence/checkpoint_release/toolhang_tc.json), [paper Table 11](https://arxiv.org/html/2610.12818v1#Sx3.SS6).
- Authors' release revision: `2bbc3ab88e3ce5cec0e2479735ec24fedf130853`.
- Authors' weights SHA-256: `0252daddd9aa19e858c20f64855de52a27e3ba52967223eacb9098c5b2835761`.
- Our weights SHA-256: `f6656e2cddeaf3879bad42fffff585238f1896347b8a46ba0d4f76627ac4c7e0`.

Complete evaluation seeds 0 and 1 for both checkpoints to match the paper's three-evaluation-seed summary.
Compare richer supervision against a matched vanilla arm on the same frozen held-out split once that study is implemented.
