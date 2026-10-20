# Full-trajectory replay trace diagnostic

The user's “ok” after the prefix-diagnostic handoff authorizes the proposed next
step: full-trajectory action/state tracing before further training. This is a new,
bounded diagnostic, not a relaunch of the completed prefix job or four-arm study.

## Frozen execution scope

Exactly two fresh Python processes in sequential, single-use Modal containers.
Use the unchanged frozen P checkpoint (`stage_frozen_staged-dense-seed7-20261020-v1`),
verified against its saved SHA-256; the existing twenty-start validation allowlist
and original order; flow seed 70007; native simulator resets with no seeding fix;
native full-trajectory budgets and task-only success predicate. No training,
checkpoint selection, new split, sealed-test access or favorable-result retries.

Retain all historical 16/20 and 13/20 reference outcomes. Record both new outcome
vectors as instrumented diagnostic observations; never replace old scores or pick
the higher replay. Each run uses the same tracing. Two repeats do not estimate
population performance or prove general determinism.

Each process executes the original evaluator through termination/per-start native
budget, without the prior 32-action cap. Enable its native recordings for all twenty
starts. Isolate results under a fresh diagnostic output directory; no existing
checkpoint, config, score or video is overwritten. Protected upstream files remain
unchanged; instrumentation is confined to sidecars/runtime wrappers.

Capture:

- Every pre-action and post-action float64 simulator state, emitted action, actual
  environment execution mask, termination/truncation flags, input-image hash and
  selected controller fields. Distinguish emitted-but-unused actions from executed
  actions when an environment is inactive.
- Each replan's environment membership, latent-history hashes, normalized proposed
  action hashes and flow-generator state before/after (read without advancing it).
  A shared batch generator can couple a start's later draws to other starts' deaths;
  identical nominal seeds alone do not imply identical per-start flow samples.
- Initial state, rendered images and controller/hidden arrays; final state; actual
  native success flags; source/checkpoint/data manifest hashes; GPU UUID/driver,
  runtime/backend flags and selected CPU-thread settings. Runtime instrumentation
  adds read/copy/synchronization overhead and is disclosed.

Compare all shared timesteps by environment and execution status. Different stop
lengths remain explicit. Locate the first observed mismatch across raw inputs,
latent histories, proposed/emitted/executed actions, controller state, physics,
termination masks and generator state. Keep read-only full traces outside Git with
hashes, preserving all compact receipts, source snapshots, and two full video sets.
If the runs agree, report failure to reproduce the discrepancy rather than a fix.
Video and numerical evidence must remain distinct; MP4 differences are lossy.

## Bounds and stop rule

Dedicated `lewam-rich-supervision-storage` Volume; RLM resources and ledgers untouched.
One concurrent L40S, 8 CPU, 96 GiB. Exactly two single-use calls, each capped at
15 minutes, child deadline 13 minutes; zero automatic retries. A runtime failure
ends this diagnostic; preserve evidence before any separately recorded repair.
Previously recorded resource proxy $0.00085992/s gives an upper function proxy
of $1.55 for both caps; reserve $2, excluding build/startup, storage and egress.

Commit and push this implementation/scope before launch. After both calls, verify
GPU shutdown, independently SHA-check and analyze traces, make a visual report with
representative actual inference, persist artifacts and commit/push the milestone.
Any further replicas, changed policy RNG protocol, new training or sealed-test work
is a separate milestone.
