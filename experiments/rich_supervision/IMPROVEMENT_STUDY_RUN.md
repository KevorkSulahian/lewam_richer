# Three bounded improvement experiments

The user said “let's do all 3”: model-weight blending, frozen-reference-anchored
fine-tuning, and task-specific supervision. This new milestone implements and runs
all three. It does not launch the final four-arm study or unlock the sealed test.

## Fixed comparisons

1. **Blending:** copy the original P and completed supervised staged endpoints;
   build three policies at supervised weight fractions 0.25, 0.50, 0.75. Interpolate
   floating parameters only; require all buffers and nonfloating state to match.
   Preserve architecture/action normalization; strict native reload every candidate.
   Evaluate fresh frozen and staged references, followed by the three blends.
2. **Action preservation:** three copies of the completed P checkpoint, same learned
   tool-box head, same train-only example/crop/noise schedule and training seed 7.
   Five epochs, 256 batches/epoch, action batch 64, dense-label batch 32. All use
   the previous staged visual schedule and body LR 1e-6, head LR 1e-3, frozen BN
   statistics and 10% auxiliary-gradient cap relative to native base gradients.
   Recipe control has no reference penalty. Anchored adds weight-1 matched-noise
   action-flow velocity distillation from the frozen P policy on 16 training histories
   per active update, using inference-style zero clean/state inputs. This is a
   local surrogate for action preservation, not a guarantee of identical rollouts.
   Teacher is frozen, eval-only and receives the same images/noise/time as student.
3. **Task-specific supervision:** third fit adds task-head gradients to anchored,
   at coefficient 0.1 alongside the tool-box loss. Control/anchored task heads learn
   on detached features, matching labels and head presentations. The extra targets
   are frame-tip/stand relative displacement, insertion-axis direction, tool-hole
   relative pose, frame/tool bilateral-contact proxies, assembled/hanging state,
   and three-frame persistent task success. All are reconstructed from the same
   train/validation dense rows as the existing head cache; no test labels generated.
   Scale translations by 0.1 m; orientations remain dimensionless. Persistent
   labels inspect only the next two states within the same demonstration. They
   are training targets, never policy inputs. Contacts are reconstruction proxies.

All three fits start from P, not from a blend or the epoch-5 staged checkpoint.
Warm-head/source hashes are fixed by existing provenance contracts. Every candidate
is fixed final epoch 5; do not choose an epoch using task outcomes. No fitting on
validation failures or validation trajectories. Validation targets report learning
only. The source P model already saw the entire demonstration pool; disclose this.

## Evaluation and source controls

Existing twenty familiar validation starts, original order and per-start budgets,
flow seed 70007, native task-only evaluator. Pin Torch intra-op 8/inter-op 4 and
CUBLAS workspace :4096:8. Fresh processes and single-use L40S containers for each
full native evaluation, including 100 initial rollouts (two endpoints + three blends)
and 60 trained-policy rollouts. No score-dependent retries or extra blend weights.
Capture complete numeric traces, replan hashes, all native videos, source/checkpoint
and label hashes, runtime settings and GPU identities. Preserve all prior results.

The shared native policy generator can couple later noise to other starts' stops.
Historical 13/20 frozen and 12/20 supervised remain unexplained. Fresh endpoint
repeats establish current context only, not global determinism. A higher validation
score is exploratory; the fifty-start test remains sealed. No significance claim
from one fine-tuning seed and twenty repeatedly used familiar starts.

## Bounds and stop rules

Dedicated project Modal Volume, no RLM resource/ledger changes. One concurrent L40S,
8 CPU and 96 GiB. Preparation max 15 minutes; task-label preparation max 15 minutes;
training max three hours (child max 165 minutes); eight evaluation calls max 20
minutes each (evaluation child 13 minutes). Zero automatic retries. Function-resource
proxy at the previously recorded $0.00085992/s totals at most **$19.09**; reserve
**$20**, excluding image build/startup, storage and egress. No long training expansion.

Tests, strict source/checkpoint/config checks and label-identity/alignment gates must
pass before their dependent stages. A failure stops its dependent work, preserves
evidence, and requires a separately recorded repair; no silent scored-rollout retry.
Commit/push completed implementation milestones and scope before launching them.
After completion, independently verify data and artifacts, make visual reports and
actual-inference comparisons, verify GPU shutdown, persist and commit/push results.

Training arms isolate the reference penalty and the extra task gradient within this
new recipe; they do not isolate every difference from earlier historical runs.
