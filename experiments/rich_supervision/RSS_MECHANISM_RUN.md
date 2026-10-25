# RSS mechanism audit and gated variant

**Run:** `rss-mechanism-20261025-v1`  
**Status:** STOPPED INCOMPLETE after v1 pre-task termination, v2 device-placement failure, and v3 deterministic-CUDA configuration failure. Readout gate unmeasured; no gradient/physical-stage result or pilot. No further retry is permitted under the explicit final-repair scope.

**Approval:** [RSS_MECHANISM_APPROVAL.json](RSS_MECHANISM_APPROVAL.json), **$15 total maximum**. The [infrastructure authorization](RSS_MECHANISM_RETRY_APPROVAL.json) and final [code-repair authorization](RSS_MECHANISM_REPAIR_APPROVAL.json) add no budget and do not relax any diagnostic or pilot gate. No further retry is permitted.

## Scope and exclusions

Diagnose why the completed Square RSS corrective policy did not improve using only
saved TRAIN corrections and development rollouts. Confirmation and TEST artifacts
must not enter mechanism, readout, fit, endpoint or hyperparameter selection.
The earlier confirmation aggregate remains historical context only.

The diagnostic performs offline model forward/gradient calculations and small
readout fits. It executes no simulator actions, policy optimizer updates or new
rollouts. Only after the prospective gate below may it authorize one new variant
fit and at most120 new development rollouts. An exact saved matched control is
required. No completed fit or valid scored attempt may be duplicated. No retry,
extra seed, endpoint search, confirmation/TEST run, promotion or RLM change is
permitted. Unused budget is not authorization to expand scope.

## Immutable inputs

- Original study: `rss-progress-20261024-v1`.
- Source checkpoint SHA256: `9a4b1e2971ef8009336af3e9787d6c013a34e847f8ad46ab6ccaa2ab228d32ae`.
- Native config SHA256: `44d2fba95193d31b43d0cf2e43d147e4f7346ae4968a4cee0056e2c7e77a854b`.
- Square dataset SHA256: `3d9d6cadfa9395c5b368c029582dd73f1d4f699c1d82f78f0875e9bded61e596`.
- Corrective preparation manifest SHA256: `f1ab11ba1af8017da4fd566fcdf48a7307c259627a468c06ec7360cdea57c475`.
- Progress HDF5 SHA256: `719f7666ce81df278c42063aac44421ce8f52dcc786c404ec42b791f8583e103`.
- Development manifest SHA256: `0729c91cd70258c1c4ea02ab8daa12364a019a0a31f2938aa76a337da648e814`.
- Existing behavioral controls: frozen, ordinary seed7 and D seed7/weight5,
  pass5, development noise seeds8107001/8107002. Checkpoint identities must match
  the original development summaries before their traces are analyzed.
- Corrective population: all131 jointly successful progress cases across93 TRAIN
  initializations. Each case contributes12 evenly spaced eligible starts when
  available; fewer only when the case has fewer eligible starts.

Large source arrays, traces, features and checkpoints stay outside Git in
`artifacts/rss_mechanism/` and the dedicated LeWAM Volume. Every downloaded or
generated artifact must have a SHA256 receipt.

## Behavioral divergence

Use frozen versus D development traces, with ordinary continuation as context.
Verify initialization, checkpoint, episode and noise identities. Align executed
steps without padding unequal trajectories into fake active actions.

For two policies, let `d_t` be the normalized seven-dimensional action RMS
difference at shared step `t`. The primary first sustained divergence is the
first five-step window with median `d_t >= 0.10`; report thresholds0.05 and0.20
as sensitivity analyses. Summarize outcome groups, divergence times and saved
physical task stages. These are descriptive associations, not causal effects;
later flow draws may differ after policies take different numbers of replans.

## Corrective readout protocol

Freeze a deterministic partition of the93 source episodes into65 fit,14
readout-development and14 audit episodes using SHA256-stable ordering with seed
`20261025` and label `rss-mechanism-probe-partition-v1`. No case or window may
cross partitions. Readout development selects ridge strength; audit is scored
once after that selection. Original source pretraining exposure remains and must
be disclosed.

Deployment-observable inputs are the native two-frame visual history and legal
previous-action inputs under center crops. Simulator state, grasp, geometry,
controller phase and native success are privileged diagnostics only. Targets are
the native ten-action chunk, valid mask and recorded post-action teacher phase.
Use fixed declared offline flow draws for counterfactual frozen-policy outputs;
these are not simulator rollouts.

Report:

- frozen-policy/teacher action disagreement in normalized and decoded units,
  per phase and action dimension, with clipping fractions and scale ratios;
- equal-capacity visual phase readout macro-F1/per-phase recall against majority
  and temporal/persistence baselines;
- visual action-readout normalized MSE against global-mean and previous-action
  baselines, with a phase-conditioned mean labeled privileged;
- episode-clustered intervals and per-episode results, not window-independent
  significance claims;
- a privileged state/phase upper-bound readout, clearly separated from any
  deployable input claim.

The primary learnability screen requires at least10% lower audit action MSE than
the stronger deployment-available global-mean/previous-action baseline. Also
report the per-episode improvement distribution and phase support; do not allow
one aggregate to hide a single-episode or single-phase result. The10% value is a
prospective engineering spending gate, not a statistical law or success claim.

## Competing gradients

On fixed matched ordinary/corrective TRAIN batches with identical flow time and
noise, measure separate action-flow gradients for encoder, projector and action
decoder. Record norms, corrective/ordinary ratios, cosine distributions and
opposing-direction frequencies. Native dynamics/regularization decomposition is
secondary where supported. All measurements are raw pre-clipping gradients;
they do not establish Adam displacement or task harm. No optimizer step or
policy checkpoint is allowed in this stage.

## Prospective stop/pilot gate

Stop after the diagnostic if any source/alignment gate fails, the10% audit
screen fails, phase support is inadequate, or no single modifiable mechanism
with an exact saved matched control is supported. A negative result must lead
to better data/history or stopping this direction, not another broad fit.

If the screen passes, freeze exactly one mechanism-linked factor before fitting:
correction influence, trainable parameter subset, or action-style anchoring.
Do not combine changes. If an existing completed development arm answers the
question, reuse it and submit no fit. A new fit otherwise starts from the same
source and retains the D seed7 five-pass data/order/noise/settings except for
the one declared factor. Evaluate only the30 development starts at the two
existing development noise seeds. Any gain is development-only and requires a
fresh confirmation design; no promotion is allowed.

## Compute and completion

Reserve at most$5 for the diagnostic and$10 for the conditional pilot within
the $15 total. Before each submission, record actual hardware/time/memory and a
requested-resource estimate including startup. The initial diagnostic target is
one L40S,8 CPU,96 GiB,3600s execution plus600s startup. Stop instead of exceeding
the total allowance. No automatic retry or next stage. Stop only the exact owned
app and preserve/read back all partial and final artifacts.

The final report must include behavioral divergence, disagreement, phase and
episode-held-out readouts, gradient interactions, the gate decision and any
permitted variant. Recompute numbers from raw evidence, inspect figures, run the
focused and standard rich-supervision tests, preserve hashes, and commit/push
only this milestone's paths. Keep unrelated state-flexibility work untouched.
