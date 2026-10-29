# Matched action-history pilot: preparation complete

**Execution completed on 30 October 2026:** see the [negative pilot results](HISTORY_PILOT_RESULTS_REPORT.md). The preparation account below is historical; do not repeat completed work.

29 October 2026. The local training/evaluation entrypoints, complete-pass schedule,
recovery checks, fit-only image cache and bounded simulator engineering check are
implemented. **No research policy fit or scored evaluation has run.** The frozen
negative paper is unchanged; no new task-success improvement is established.

## Fixed comparison

The [machine-readable contract](HISTORY_PILOT_CONTRACT.json) fixes four trained arms
plus the unchanged source checkpoint:

| Arm | Inputs | Data |
|---|---|---|
| Original ordinary | Images | Ordinary |
| Original rich | Images | Ordinary plus corrections |
| History ordinary | Images plus previous executed commands | Ordinary |
| History rich | Images plus previous executed commands | Ordinary plus corrections |
| Frozen reference | Images | No adaptation |

All fits start from the same source checkpoint. Each sees all 10,640 ordinary
starts exactly ten times: **106,400 ordinary examples and 26,600 optimizer
updates per arm**. Rich arms additionally see all 7,791 corrective starts exactly
ten times: **77,910 corrective examples**. There are 72 ordinary fit episodes and
113 fit correction traces across 68 episodes, including 37 progress-only traces.
Development/audit traces are excluded from fitting and the cache.

Each update has four ordinary examples. A deterministic set of 1,948 updates per
pass also has a corrective microbatch, spread across the 2,660 updates. Its last
batch has three examples; there is no duplication to fill a batch. Each native
microbatch loss is a mean. Rich updates add the corrective objective with unit
weight to the ordinary objective. Thus updates and ordinary exposure are matched;
total examples and compute are intentionally greater in rich arms.

The native action/world/SIGReg weights remain 1/1/0.04. AdamW uses learning rate
1e-5, weight decay 1e-4 and gradient clipping at norm 1, with no learning-rate
schedule. Images receive a fixed 202×202 center crop and native normalization;
there is no random augmentation, history corruption, new encoder, residual-action
target, geometry loss or gradient-balancing factor. Only pass 10 is scored.
This is a newly specified pilot recipe, not a replay of the historical RSS fits.

## What was exercised

| Check | Result and scope |
|---|---|
| Coverage and deterministic order | Exact complete-pass coverage at real population sizes |
| Four-arm initialization | Strict source parameter parity and matching optimizer settings |
| Interrupted optimization | Bitwise identical final model and AdamW state after synthetic CPU interruption/resume |
| Recovery protections | Contract/coverage checks, completed-run rejection, exclusive fit lock, atomic latest checkpoint |
| Failed checkpoint write | Prior checkpoint and partial bytes retained; later saves do not erase failed partial output |
| Native simulator boundary | Six unscored actions in segments of four and two, execution prefix two, reset verified |
| Applied-action history | Exactly equals normalized post-clipping commands after successful stepping |
| Native train-mode path | Three rich forward/backward/clip repetitions; no optimizer step; BN buffers restored afterward |
| Evaluation output | Synthetic termination, video/trace writing and repeated-case rejection passed |
| Frozen paper | Audit passed |

The six actual simulator actions used an unchanged source-initialized model and
one fit starting state. They establish an engineering path, not recovery ability
or success rate. Full GPU optimizer recovery and long training remain unexecuted;
the exact optimizer-replay check used a small synthetic CPU model. Synthetic
tests perform optimizer updates, but no research policy was fitted.

Final software checks: **268 passed, 16 skipped** in the lightweight suite;
**17 native history/model checks plus seven pilot checks** passed. Extra skips
are Torch-dependent checks unavailable in the lightweight environment.

## Rendering was the practical bottleneck

The uncached provider took 4.66 seconds to load the first shuffled ordinary batch
and 4.08 seconds for the corrective batch. Repeating those operations throughout
training would waste much more time than the model computation.

We therefore materialized **29,616 fit-only frames in 185 source shards**, taking
636.5 seconds locally and occupying **3,626,530,336 bytes** (about 3.63 GB).
The cache is outside Git, memory-mapped and checked against per-file hashes.
Materialization restores saved simulator states but executes no simulator actions.
The 113 corrective shards retain their pre-takeover histories and final image;
only post-takeover starts enter the corrective sampler.

All shard hashes passed. A sampled four-window batch from each source matched
the uncached native provider exactly, including images, targets, masks and history.

| Batch-loading measurement | Ordinary | Corrective |
|---|---:|---:|
| Uncached first sampled batch | 4,655 ms | 4,082 ms |
| Cached first-pass median, including first-touch verification | 44.1 ms | 47.2 ms |
| Cached repeated-pass median | 3.58 ms | 3.41 ms |

Cached timings cover two passes over the first eight schedule updates: eight
ordinary and six corrective batches each pass. They reflect a warm OS cache,
not a full-training throughput benchmark. The source and cached samples differ
in cache state, so these timings are engineering measurements, not a controlled
scientific comparison of learning methods.

## Resource envelope

Local RTX 4090 Laptop GPU, pinned native runtime, FP32:

| Measurement | Value |
|---|---:|
| Rich train-mode update: two sequential B4 backward passes plus clipping | 90.0 and 88.2 ms after warmup |
| Peak allocated GPU memory, including modeled Adam moment arrays | 593,466,880 bytes (566.0 MiB) |
| Modeled two FP32 Adam moment arrays | 127,134,008 bytes |
| Engineering model/moment snapshot | 190,851,068 bytes; 0.156 seconds to write |

Moment arrays were explicitly allocated zeros for sizing; no optimizer step was
timed or represented as executed. Initial model parameters stayed unchanged;
train-mode running buffers were restored before the simulator check.

As a deliberately conservative arithmetic scenario, charging every update the
measured rich cost plus both warm cached loaders gives roughly **43 minutes per
26,600-update fit**, or roughly **three hours for all four fits**, before optimizer
kernels, startup, interruptions and evaluation. This is an extrapolation from
small samples, not a completion guarantee. Ordinary-only updates should require
less work, but their full-run time has not been measured.

The contract caps each fit invocation and each arm's evaluation at **two hours**
and requires **50 GiB free storage** before execution. A time-limited fit stops at
a recovery checkpoint. Any continuation is explicit; no automatic retries or
budget expansion occur. Latest checkpoints are saved every 100 updates and at
pass boundaries or orderly stops. An abrupt crash can lose fewer than 100
uncommitted updates, replayed from the last saved cursor. Losses, example counts
and pre-clipping gradient norms are retained in the checkpoint ledger.

No paid resources are authorized or launched. These are local runtime/storage
bounds, not a cloud price quote or an invoice. Full evaluation duration remains
unmeasured.

## Prospective evaluation

The contract fixes all 24 existing development episodes at their first saved
state, with XML/state hashes, two declared flow seeds and horizon 400. Each arm
gets the same 48 cases, with a two-command execution prefix and raw clipping to
[-1,1]. Four trained arms plus frozen reference give **240 planned rollouts**.
These are 24 starting situations with repetitions, not 240 independent starts.

This development set has already supported diagnostics and overlaps source
pretraining. It is a screening set, not fresh confirmation. No old confirmation
outcomes are used to tune or rank this pilot. A candidate must improve by at
least five percentage points over its same-architecture ordinary control to be
considered for replication; independent training seeds and fresh locked evaluation
would still be required. A bigger score than original ordinary alone cannot
identify the value of richer supervision.

The evaluator accepts only the fixed final checkpoint bound to this contract.
Each case creates a single-use output directory, records video/actions/states,
and preserves partial failures. It does not automatically repeat failed/scored
cases. No outcomes from this evaluator exist yet.

## Entry points and next action

- Preparation: `scripts/rich/prepare_history_pilot_contract.py` (already completed).
- Fit: `scripts/rich/run_history_pilot.py`, explicit `--execute-local`, one named
  arm/output at a time; `--resume` only for an existing incomplete checkpoint.
- Score: `scripts/rich/evaluate_history_pilot.py`, explicit `--execute-local`,
  one arm/output at a time. Fitting never starts scoring automatically.

Both execution commands require `--contract
experiments/rich_supervision/research_v2/HISTORY_PILOT_CONTRACT.json` and enforce
the bound source hashes. They reject ordinary invocations without the explicit
execution flag. The immediate research next step is to execute this bounded local
pilot, retain every arm and report richer-minus-ordinary and frozen comparisons.
That execution has not been started by this preparation milestone.

Evidence: [engineering profile](history_pilot_evidence/profile.json),
[six-action check](history_pilot_evidence/simulator.json),
[cache verification](history_pilot_evidence/cache_validation.json),
[readback validation](history_pilot_evidence/validation.json).
Large cache and snapshot files remain under `artifacts/research_v2/` outside Git.
The profile's earlier runner source is archived with its exact hash; subsequent
locking, coverage checks and failure-preservation changes have separate passing
tests. An initial pre-launch contract is retained alongside the final contract's
evidence; neither has launched a fit or evaluation.
