# Can weight-space LP help LeWAM?

Reviewed 2026-11-11. The [requested blog](https://nathan.rs/posts/weight-space-lp/) returned an access error (HTTP 403 on direct fetch). I read the author's [repository write-up](https://github.com/nathanrs/weight-space-lp/blob/main/docs/WRITEUP.md), [solver implementation](https://github.com/nathanrs/weight-space-lp/blob/main/src/wslp/lp.py), and [benchmark report](https://github.com/nathanrs/weight-space-lp/blob/main/results/benchmarks/README.md). Git blob IDs: write-up `bda4e1a99216f79791810edbdc29e8ef701acc13`, solver `80deb7e69adeb899428fd4187e248e73a9eae5b6`, benchmarks `f046e66f1667e897396d648b7115d5b5dea31d9b`. This is an author-reported reproduction/extension, not independent verification by us.

## What it contributes

The method fixes a rank-one output direction u, then solves for feature weights v in ΔW=u vᵀ. Its constraints suppress a measured unwanted direction while limiting change on preservation examples. L1 promotes sparse edits; slack makes conflicts visible. Direction and layers are upstream choices, not outputs of the LP. Its heuristic-direction condition still inherits the agent's layer selection. The author selected a configuration on a development set before independent confirmation. [Method and caveats](https://github.com/nathanrs/weight-space-lp/blob/main/docs/WRITEUP.md).

On MATH-500, the reported base, agent, LP with agent direction, and LP with heuristic direction accuracies are 7.0%, 50.9%, 51.7%, and 47.8%. The LP–agent paired difference is 0.8 percentage points with SE 1.1. This is Qwen reasoning-loop repair, not a robotics or world-model experiment. [Benchmark table](https://github.com/nathanrs/weight-space-lp/blob/main/results/benchmarks/README.md).

A constant steering baseline performs similarly, and stronger intervention can stop loops while damaging reasoning. The write-up also warns that teacher-forced metrics rank edits incorrectly. These findings argue for simple controls and actual task outcomes, not a claim that selected neurons uniquely encode the failure. [Analysis](https://github.com/nathanrs/weight-space-lp/blob/main/docs/WRITEUP.md).

## Application to our project — inference, not established transfer

1. **Replace edit search after diagnosis.** A successful intervention can provide FIT targets; an LP can then select sparse weights and strengths. It cannot rescue an unsupported diagnosis or create corrective labels. The current transport test remains fixed; this review does not change its arms.
2. **Make preservation explicit.** Fit corrected examples and successful controls jointly, report slack and actual saved-dtype violations. Identical features requiring incompatible edits should show a conflict, not be called a successful repair.
3. **Separate mechanism from implementation.** Compare constant bias/steering, our existing ridge compiler and LP. Similar task outcomes from disjoint supports would weaken neuron-specific causal claims. Sparse support alone is not mechanistic interpretation.
4. **Test early observability.** Labels derived after failure can distinguish failure consequences rather than causes. Use preceding, phase-aligned FIT examples and group splits by physical start. Our first-loss phase confound is a direct example of this risk.

Our output is a continuous action-flow velocity, not an LLM residual-loop direction. Lateral command scaling generally changes both X and Y by a state-dependent amount; a single fixed direction is not guaranteed. Begin with two restricted output rows and explicit targets, rather than importing language-model layers, neurons or numeric margins.

## Implementation added here

`transport_targets.py` converts desired preclip raw commands into fixed-input final-Euler velocity targets. The native model does Euler updates `actions += v_action/n_flow_steps`; the policy then unnormalizes with its own statistics. Only X/Y change; unselected coordinates stay exactly untouched. Earlier-step and hidden-state changes still require full replay.

`lp_target_compiler.py` is an independently written SciPy/HiGHS affine-row solver with two-sided target bands, preservation bands, L1 cost, bounded parameter changes and explicit slack. This differs from the author's one-sided suppression formulation. It requires qualified FIT provenance; no real bank has been fitted by adding this code. Tests cover exact separable targets, incompatible preservation, provenance rejection and Euler/clipping semantics. A successful LP status means a constrained optimization problem was solved, not that a robot was repaired.

We did not install or execute the external repository. The code review found solver-specific caveats: the HiGHS wrapper permits a time-limit solution and the PDHG stopping check uses objective stability, not a general closed-loop certificate. Our adapter requires solver success and verifies residual constraints. Neither approach proves native behavior preservation.

## Decision

Useful as a **conditional compilation baseline**, with possible value in reducing LLM trial-and-error and exposing feature/target conflicts. It does not remove our current causal-evidence and FIT-provenance requirements. Any future LP versus ridge versus bias comparison must use the same eligible FIT bank, fixed validation selection, parameter budget and independent native evaluation. No direct-API calls are needed to solve these LPs.
