# Completed checkpoints: matched evaluation and failure stages

**Neither trained checkpoint beats frozen on this fixed comparison.** Ordinary fine-tuning: 2 gained / 7 lost versus frozen; Supervised staged: 3 gained / 3 lost versus frozen on the same 20 familiar starts.
The supervised checkpoint rescues **3** frozen failures
and loses **3** frozen successes in this comparison.
The supervised checkpoint is unchanged from its earlier 12/20 evaluation: a different
replay score is evaluation variation, not a new training improvement.

| Policy | Native complete-task success | Paired change against frozen |
|---|---:|---|
| Frozen | 16/20 (80%) | Reference |
| Ordinary fine-tuning | 11/20 (55%) | +2 gained / −7 lost |
| Supervised staged | 16/20 (80%) | +3 gained / −3 lost |

![Measured outcomes on all twenty starts](figures/matched_evaluation_results.png)

## What this comparison establishes

The primary comparison uses the already completed ordinary and supervised staged final
epoch-5 checkpoints. All three originate from our completed 13-hour P training run.
No new training occurred. Frozen is predeclared repeat 0 of
the [completed full replay](FULL_REPLAY_REPORT.md), which scored 16/20 in each of
two distinct-GPU runs with byte-identical traces. It is reused once as the reference,
not selected or pooled after inspecting these results.

The ordinary rollout passed before the separate offline stage analysis hit its
150-second cap. That failed invocation is retained. A recorded repair reused its
saved trajectory and the frozen trajectory. The first analysis-only repair was
cancelled after identifying repeated NPZ-member decompression; its partial evidence
and a conservative wall-time cost proxy are retained. The successful reader builds
one simulator and materializes the post-state array once per analysis process,
then submits only the unfinished supervised evaluation. That analysis recovery
did not rerun the ordinary rollout. Repair compute is included below.

**Thread-setting control:** the initial ordinary invocation used 8 Torch inter-op
threads, versus 4 in the reference and supervised run. Its valid 11/20 result and
all evidence remain preserved, but it is not used in the primary matched comparison.
One separately predeclared ordinary control pins inter-op threads to 4 before model
initialization, then evaluates the same checkpoint/start allowlist. This control is
chosen for settings compliance, before its outcome is known; no score-based selection.
The historical source of score variation is still unresolved, and this does not
establish a causal effect of thread count.

The original thread-8 versus controlled thread-4 action and post-state comparison
is preserved in `ordinary_thread_control_numeric` in comparison.json. This describes
one checkpoint and two fresh runtime contexts; it does not establish general
thread invariance or explain the earlier frozen/supervised score discrepancies.
**Every executed action and post-action state matched exactly across the two ordinary controls over 1,360 global steps.**

All twenty starts, initial images/states/controllers/hidden numeric arrays, native
budgets, flow seed 70007, dependency versions and backend/thread settings match the
reference. Upstream evaluator, policy and simulator wrappers remain byte-identical.
The tracing sidecar now selects the explicit checkpoint from a fixed SHA allowlist;
it makes no policy-action or RNG-protocol change. Full source/checkpoint/trace hashes
are retained in [comparison evidence](evidence/modal/matched-evaluation-20261020-v1/matched_evaluation/comparison.json).

The native batched evaluator shares policy-generator state across active starts:
different success times can change subsequent random-draw assignment. This matches
the original benchmark; a matched seed does not guarantee identical per-start flow
draws across policies. Instrumentation adds read/copy overhead. The reference was
run previously, not concurrently with the new evaluations.

## Where failures happen

![Reconstructed task milestones and failure stages](figures/matched_evaluation_stages.png)

| Policy | Frame never assembled | Assembly reached, lost by end | Assembled at end, hanging incomplete |
|---|---:|---:|---:|
| Frozen | 4 | 0 | 0 |
| Ordinary fine-tuning | 5 | 0 | 4 |
| Supervised staged | 2 | 1 | 1 |

These categories are exclusive among native failures. Assembly-ever and assembly-at-end
are distinct. Grasp is a bilateral finger-contact proxy. Task phases come from
restoring every actually executed post-action state in a separate simulator process,
without taking actions. Restored initial RGB matches are
20 / 20 / 20 of 20;
reconstructed terminal success agrees with native flags on
19 / 19 / 20 of 20
(frozen / ordinary / supervised). Full per-start stage records are retained.
`sim.forward()` recomputes contacts, which can differ from live-step cached contacts;
native task flags control success throughout. Stage observations locate incomplete
behavior and do not prove that missing labels caused it.

The supervised replay reaches frame assembly on
**18/20** starts,
versus **16/20**
for frozen. That stage count is separate from complete-task success: improved
assembly coverage can coexist with incomplete hanging and lost successes elsewhere.

## Watch the actual inference

[Open all sixty recordings](http://127.0.0.1:4178/) with three-policy playback,
start selection, outcome filters, seeking and speed controls. They represent twenty
unique familiar situations. The GIFs below are explicitly selected diagnostic examples:
first supervised gain, first supervised loss and first all-policy failure in manifest order, when present.
They are not representative performance samples. Playback is accelerated 8× and
holds shorter recordings on their last frame so longer failures remain visible. All full videos remain in the viewer.
Native panel recordings include an inactive tail after a start terminates while
other batch members continue. Derived agent-camera clips stop after that start's
validated executed-action count; all 60 frame counts are checked independently with
ffprobe. Frame zero follows action zero. Original batch recordings remain unchanged.

**Start 2 · episode_00025**

![Actual inference](figures/matched_inference_start_1.gif)

**Start 7 · episode_00067**

![Actual inference](figures/matched_inference_start_6.gif)

## The frozen policy's remaining bottleneck

All four native frozen-policy failures showed bilateral finger contact with the
frame at some point, but none reached the simulator's frame-assembly predicate.
Contact is a grasp proxy, not proof of a stable grasp. This focuses the next
investigation on grasp stability and frame-to-stand positioning/orientation during
insertion. It does not show that extra labels would necessarily fix the behavior.

![Every frozen-policy failure, beginning to end](figures/matched_frozen_failures.png)

The supervised policy's gains and losses make preserving successful behavior an
immediate research target. Before more training, a separately bounded replay of
this supervised checkpoint in the verified harness would check whether its current
score repeats: the historical 12/20 versus current score is still unexplained.
A subsequent proposed pilot would constrain policy changes toward the frozen
model's actions while retaining useful supervision. Frame-tip/stand relative pose
and grasp stability are possible task-specific targets after the behavior-preserving
control is established. Simulator signals would be training-only; inference would
still use images. These are hypotheses, not implemented or launched runs.
Require a reproducible validation gain with acceptable lost-success counts before scaling up.

## Historical results and limits

The prior staged study remains **13/20 frozen, 11/20 ordinary, 12/20 supervised**.
Changed outcome indices for every policy are recorded in comparison.json. The cause
of the historical frozen discrepancy remains unresolved; no old score was replaced
and no valid failure was retried to obtain a better result.
The supervised checkpoint's historical score also differs from the current replay.
The identical frozen reference replay does not establish repeatability for every
fine-tuned checkpoint. No additional supervised replay has been launched here.
Against the corresponding historical staged-study recordings, current exact MP4
matches are 0 / 20 / 0
of 20 (frozen / ordinary / supervised). Video equality is distinct from full-precision
numeric-trace equality; historical fine-tuned action/state traces were not captured.

Only one additional-training seed and twenty familiar validation starts are available.
The P source checkpoint already saw the demonstration pool before these fine-tuning
splits. These measurements do not establish unseen-data generalization, statistical
significance, or a general method ranking. The sealed fifty-start test stays untouched.
The staged recipe changes trainability, learning rates and update counts as well as
supervision; its comparison does not isolate the causal effect of labels.

## Persistent evidence

- [Declared scope](MATCHED_EVALUATION_RUN.md), [all measurements](evidence/modal/matched-evaluation-20261020-v1/matched_evaluation/comparison.json),
  [executed source manifest](evidence/modal/matched-evaluation-20261020-v1/source_manifest.json).
- All 60 primary native videos are SHA-verified. Traces and replan streams are SHA-verified;
  the frozen files are reused unchanged. There are 60 new rollouts: 40 in the primary
  matched comparison and 20 in the retained original ordinary thread-8 run.
- Volume `lewam-rich-supervision-storage`: raw results
  `/results/rich_supervision/modal/matched-evaluation-20261020-v1/matched_evaluation/`;
  frozen traces remain under `/results/rich_supervision/modal/full-replay-20261020-v1/full_replay/repeat_0/`.
- Report and viewer persistent prefix `/artifacts/matched_evaluation/matched-evaluation-20261020-v1/`;
  local viewer `/home/hero/lewam_richer/artifacts/matched_evaluation_viewer`. Raw datasets, checkpoints, MP4s and full binary traces stay outside Git.
- New-call compute proxy **$1.505**, not an invoice; excludes image startup/build,
  storage and egress. No RLM resources or ledgers were modified.

Task-relevant supervision, any new training, multi-seed replication and final-study
evaluation remain future work requiring a separately declared milestone.
