# Trajectory audit and research decisions — 10 November 2026

The fixed LLM edit has a consistent immediate action effect but mixed task effects.
It lowered the first x command on all eight independent starts (mean −0.07983,
range −0.09131 to −0.07185 clipped controller-command units). It repaired one
failure and regressed two successes. This supports action-output sensitivity and
coordinate localization; it does not establish reliable repair or a grasp circuit.

![All eight paired outcomes and aggregate counts](outcomes.png)

The four conditions are injected rich bias (A), fixed LLM edit (B), clean rich /
exact inverse (C), and one matched-size coordinate5 bias control (D). These labels
are local to this calibration, not the paper's six A–F methods. The observed primary
difference B−A is−12.5 percentage points; paired bootstrap95% interval[−50,+25]pp.
The sample contains eight independent physical initializations and one flow draw
each. It cannot establish population equivalence or superiority of any condition.

## What the saved evidence verifies

All32 trace hashes match the native outcome receipts. Every condition shares the
same initial RGB with its paired baseline and exactly matches the available
flow-noise prefix. Initial state reset equality was checked by the native runner.
A separate offline cross-check found zero state-hash overlap with the saved
200-start historical panel, both16-start discovery manifests, and the one-start
control-preflight manifest. This does not establish absence of source-pretraining
exposure. The new eight starts are now exposed; the older eight sealed pilot seeds
remain closed. No outcomes or corrections from either panel may become training
or selection data while retaining a held-out label.

The LLM patch first changes the command at action0 on all eight starts. That first
command comparison has matched image/history/noise. Later commands depend on
increasingly different observations, so later differences cannot isolate a direct
parameter effect. Do not interpret action-index alignment as matched physical state.
The bias is an action-flow output offset; it is not meters, physical speed, or an
instruction to move the nut a fixed distance. One random-coordinate control does
not provide a distribution of random-edit outcomes.

## All paired outcomes

| Start | Injected | LLM | Clean | Control | Injected / LLM actions | LLM vs injected |
|---|---|---|---|---|---:|---|
| 0 | S | S | F | F | 255 /157 | Preserved, faster |
| 1 | S | S | S | F | 115 /151 | Preserved, slower |
| 2 | S | F | S | S | 108 /400 | Regression |
| 3 | F | S | S | F | 400 /132 | Repair |
| 4 | S | S | F | S | 127 /187 | Preserved, slower |
| 5 | S | F | F | F | 163 /400 | Regression |
| 6 | S | S | S | S | 120 /134 | Preserved, slower |
| 7 | S | S | S | S | 108 /121 | Preserved, slower |

Steps-to-success comparisons apply only where both succeed; do not average a
400-action failure horizon as if it were a completion time.

## Start2: a regression before successful placement

![Start2 saved frames](start_2_frames.png)

Injected, clean and control conditions succeed. The LLM-edited trajectory remains
near the nut's starting region in the displayed frames and reaches its400-action
horizon. The clean policy also spends substantial time there but eventually
succeeds at249 actions. The filmstrip suggests delayed/unsuccessful pickup or
transport in B; it does not verify contact state or the precise failure event.
This is not evidence that clean parameters uniquely define a good trajectory.

![Start2 commands](start_2_commands.png)

## Start3: repair despite incomplete visual evidence about placement

![Start3 saved frames](start_3_frames.png)

The injected policy transports the nut to the peg area but fails native success;
the LLM and clean conditions succeed at132 and128 actions. Merely reaching the
peg area is insufficient evidence of task completion. Alignment, insertion, or
release timing are candidate explanations, not identified causes. The matched
control also fails. Native success receipts determine the labels, not visual guesses.

![Start3 commands](start_3_commands.png)

The x and gripper histories separate as closed-loop trajectories diverge. They
motivate examining event order but cannot demonstrate that gripper timing caused
this repair. An event-local intervention would require exact state/history/buffer
restoration and separate qualified execution.

## Start5: another regression, with clean also failing

![Start5 saved frames](start_5_frames.png)

Injected succeeds at163 actions; LLM, clean and matched control all fail by400.
The LLM endpoint visibly differs from the successful peg placement. Removing the
injection therefore does not necessarily restore task success on a given start.
This is direct evidence against treating this scalar perturbation as uniformly
damaging across distributions. It does not mean corruption improves the population.

![Start5 commands](start_5_commands.png)

## Observation, interpretation, and missing evidence

Measured: coordinate identity, exact edit, first-command effect, paired task
outcomes, episode lengths, shared reset imagery/noise, and saved trajectory images.
Interpretation: the scalar acts as a policy calibration parameter whose useful
value can depend on the initial state and downstream feedback. This is compatible
with the evidence, but the small panel does not identify the best value or an
underlying learned mechanism. The LLM's median-of-other-dimensions rule is a
heuristic; action dimensions have different semantics.

Missing: quantitative contact/grasp/lift/release events for these independent
traces, interventions at those events, multiple flow draws, random-control
replications, independent editor sessions, and a matched original-checkpoint study.
Perception failure, insufficient recovery skill, and covariate shift remain open
hypotheses. The editor received text/arrays, not these image attachments.

## Recommended next decision

First strengthen perturbation qualification and evidence usability, using a
predeclared development panel. Do not send this failed independent panel back to
the editor and subsequently call it independent. If a fault family is reproducibly
harmful, run fresh blinded healthy/fault audits with fixed controls and independent
starts. If that condition fails within its budget, close it rather than expanding
search after each disappointing result. A separate natural-failure mechanism study
can proceed only with an explicit hypothesis, qualifying intervention, and scope.

The [full roadmap](../RESEARCH_ROADMAP_20261110.md) records completed work,
remaining implementation, alternative paths, and paper deliverables.

## Reproduction and verification

Run from the checkout with the existing native interpreter:

```bash
../artifacts/research_v2/native_runtime/bin/python \
  experiments/weight_space_repair/trajectory_audit_20261110/analyze.py \
  ../artifacts/research_v2/calibration_independent_20261110_v1 \
  ../artifacts/research_v2/trajectory_audit_NEW_OUTPUT
```

Single-use output; no simulator/model construction, inference, training or API.
Raw NPZ and generated working files remain under artifacts/research_v2; the script,
figures, metrics, source hashes and verification receipt accompany this report.
Visual checks cover the exported figures, not an interactive viewer. Some early
success rows repeat their endpoint in columns beyond termination; labels show the
actual action count. Native simulator version warnings are retained in run logs.
