# Bounded evaluation replay diagnostic

Resume authorization: the user said “resume now” after the completed staged-study
handoff named evaluation repeatability as the next priority. This is a separate
engineering diagnostic; no training, checkpoint selection, sealed test or final
four-arm study is launched. All prior task outcomes remain intact.

The unchanged P policy scored 16/20 and then 13/20 on the same nominal twenty-start
validation manifest. Cause is unresolved. Read-only source inspection found:

- Native evaluation seeds the flow-matching generator, but not global Python,
  NumPy or Torch RNGs.
- Stable-worldmodel 0.1.1 dataset evaluation resets from the dataset `seed` column;
  when absent this is None. Its top-level evaluate `seed` argument is unused in
  this dataset path.
- RoboMimicGCEnv.reset accepts a seed but does not forward it. Robosuite 1.5.1
  uses both global NumPy draws and a private default_rng in its constructor.
- Initial policy pixels are populated from dataset images after simulator state
  restoration; identical first policy images do not establish identical controller
  or full simulator state. Existing controller synchronization remains unchanged.

## Frozen scope

Use the original P weights and the existing staged frozen policy/config/FT provenance
(the frozen file SHA is in its evaluation_outcome.json), policy flow seed 70007,
and all twenty familiar validation starts, in their existing batch order.

Six fresh Python processes, run sequentially: two repeats each of:

1. `native`: original random initialization behavior, instrumented read-only.
2. `seeded`: fixed process seeds (71000), per-environment constructor seed 71000+i,
   and global NumPy/Python seeding immediately before each environment reset.
3. `deterministic`: identical to seeded, additionally Torch deterministic algorithms,
   CuDNN deterministic=True and benchmark=False. Fail on unsupported operations.

Each process takes only the first **32 simulator actions per start**. The diagnostic
changes the World-level maximum steps to 32 and disables video writing; native
success predicates, policy, twenty-start batch, action units, per-environment native
budgets and all protected source files remain unchanged. These are **120 short
trajectory prefixes (3,840 maximum environment actions)**, not task-success trials.
Do not interpret their success metrics as new benchmark results. No retries of valid
runs and no adaptive repeats. A runtime failure ends the declared diagnostic.

Capture initial restored full state, selected MuJoCo hidden arrays and controller
fields; hash actual rendered initial RGB independently of dataset policy input;
record every step's raw policy-input pixel hashes, float64 simulator state, emitted
actions and current controller fields. Preserve numeric traces outside Git, compact
hashes/difference receipts in Git, and runtime package/source hashes. Instrumentation
must not advance physics, sample extra actions or update controller state.

Compare repeat pairs for the first exact divergence, maximum absolute numeric
changes and whether initial raw observations, state/controller data and actions match.
A repeatable seeded prefix is evidence for that bounded setting only; it does not
establish full-trajectory determinism or explain historical outcome flips by itself.

One dedicated Modal L40S, 8 CPU / 96 GiB, one container, zero retries, 30-minute
function limit and 27-minute shared child deadline. Approximate requested-resource
proxy upper bound $1.55 using the previously recorded $0.00085992/s rate; reserve
$2 for the function, excluding image build/storage/egress. No RLM resources changed.

After completion: stop/verify GPU idle, preserve all traces, create a visual diagnosis,
commit and push code/results. Any later full-length seeded replay or training study
is a separate milestone; this diagnostic does not silently replace old scores.

## Preserved constructor failure and bounded continuation

V1 completed both native prefixes with exact numeric equality, then seeded_0 failed
before environment construction/actions: ToolHang.__init__ rejects `seed`. The
attempt stopped and its logs/source/partial summary remain under V1. No valid
prefix or task failure is retried.

V2 repairs seed injection at robosuite's MujocoEnv base constructor using a runtime
sidecar, verified by a restricted-task-signature regression test and an assertion
of every constructed simulator's actual seed. It reuses the two completed V1 native
prefixes and executes only the four outstanding seeded/deterministic processes.
The base intervention is disclosed; protected source files remain unchanged.
V2 timeout 20 minutes / shared child deadline 17 minutes. Combined requested-function
proxy is bounded by the measured completed V1 duration plus this cap (below $2);
no extra valid trials, training, test access or full-length rollouts are introduced.
