# Interpretation of the rich bias calibration

The LLM edited exactly `action_out.1.bias[0]`, the x component of the final
linear action-flow output head. Clean rich value: +0.0725404099. Our deliberately
injected +0.25 perturbation yielded +0.3225404024. The submitted value was
−0.0132943941, the median of the other six components. It identified the injected
coordinate but did not recover the original scalar; it overshot the clean value
by about −0.0858348. Comparing components with different action semantics is a
heuristic, not an established clean-value estimator.

`lewam/models/lewam.py` defines action_out as LayerNorm then Linear. During flow
sampling, its predicted action flow is integrated at each step by
`actions = actions + v_action / n_flow_steps`. Thus this bias contributes to the
x component throughout generation of an action chunk. Downstream predictions
also depend on the changing integration state; final commands are not a simple
constant physical displacement. Policy execution applies checkpoint-specific
action standard deviations and means. The value is neither meters nor physical
robot velocity. This is direct policy action generation, not a dynamics repair.

On four paired snapshots, the editor reported a mean reduction of 0.0813 in the
first two native x commands and smaller other-axis changes. Paired native practice
success changed 1/4→3/4: two repaired failures, one preserved success (26 steps
slower), one persistent failure. Clean rich scored2/4 on those same starts. One
repaired case had also failed under clean rich. These observations do not imply
that the LLM recovered a unique correct parameter or a clean-policy mechanism.

Observability: numerical access to weights, activations, attention, predictions,
and simulator feedback made hypotheses inspectable. Localization: the intervention
support matches the injected coordinate. Causal evidence: the fixed intervention
changed behavior under matched initializations and flow noise. Mechanistic depth:
we have a short functional chain, output bias → x commands → trajectories, with
observed task outcomes. We have not established the exact contact/grasp pathway,
a learned circuit, or why rich fine-tuning differs from the original checkpoint.
Attention patterns and weight outliers alone do not prove those explanations.

Independent check: freeze the submitted patch before new outcomes; compare damaged,
fixed editor, clean/exact inverse, and one matched-size alternative-coordinate
control on eight new starts. This is a small independent calibration panel, not
full six-arm confirmation. One random control is insufficient to estimate a random
edit success distribution. No tuning or replacement starts after outcomes; retain
all failures, regressions, partial runs and resource stops. Existing sealed pilot
seeds remain unopened. See independent_start_receipt.json for the frozen scope.
