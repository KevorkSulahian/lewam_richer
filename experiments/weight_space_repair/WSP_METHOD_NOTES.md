# Weight-Space Programming: techniques to retain

## New direct robot precedents — search2026-11-09

These primary sources update the earlier shortlist:

- [Can LLMs Debug Robots by Editing Their Weights?](https://arxiv.org/html/2611.09376v1),
  November6 preprint: Astra, pi0.5 lexical repair, and FastWAM policy investigations.
  Separate retained lexical improvements from declined recovery/robustness edits.
  Public artifact links are described as forthcoming in this revision.
- [Robotics Weight Editing](https://cuzyoung.github.io/robotics-weight-editing/en/),
  author project report: Opus5.5, pi0.5 prefix repair and action-tempo changes,
  with closed-form weight fitting and subsequent real-robot tests. This is a
  different protocol from strict no-training iterative WSP.

Treat results as author-reported, not independently reproduced here. Action-only
evaluation of a world-action architecture does not demonstrate repair of its
predictive dynamics. A generic first-application-to-robotics novelty claim is no
longer defensible; our controlled original/rich and causal-localization questions
still require distinct empirical evidence. No run, installation or model call was
performed in this literature update. The previous implementation review follows.

Updated2026-11-09. User preference: search Weight-Space Programming (WSP)
and direct replications/follow-ups. General model-editing papers are background,
not substitutes for general-purpose LLMs reasoning about and writing weights.
This note supersedes the broader search emphasis in LARGE_MODEL_METHOD_REVIEW.md.
No new LLM call, experiment, installation or paid job was performed for this review.

## Closest implementation to inspect

[OpenWSP](https://github.com/openwsp/openwsp), independent of the original authors,
implements a tensor kernel, counted inference service and versioned edits.
Its published live0.8B-model attempt scores12.9% on MATH-500; replay of the authors'
released edit scores50.6% locally. Other final evaluations remain pending in the
inspected snapshot. These distinguish a new editing attempt from calibration.
They are reported repository measurements, not independently rerun here.

Pinned inspected revision: `8d09276736034f6874bb40e7019247c9541a5551`.
Its architecture documentation says the original Experiment8 harness was not
published; OpenWSP reconstructs the public contract from prompts and logs. Thus
even this implementation must not be called the recovered exact original harness.

Useful engineering details, from its separate documents:

- [Architecture](https://github.com/openwsp/openwsp/blob/8d09276736034f6874bb40e7019247c9541a5551/docs/architecture.md):
  immutable originals, current-edited tensor reads, persistent numerical variables,
  and inference outside the kernel. Kernel protocol checks alone are not OS isolation.
- [Edit format](https://github.com/openwsp/openwsp/blob/8d09276736034f6874bb40e7019247c9541a5551/docs/edit-format.md):
  versioned sparse or factored tensor patches, exact evaluated-dtype values and
  base/edited hashes. Its BF16 convention must be adapted explicitly for LeWAM FP32.
- [Codex editor](https://github.com/openwsp/openwsp/blob/8d09276736034f6874bb40e7019247c9541a5551/docs/codex-editor.md):
  exact conversation UUID continuation and durable request identities, rather than
  restarting an uncertain attempt. Request-construction checks differ from live-model validation.

## Research techniques and their status

| Technique | Direct WSP source | What to remember for LeWAM |
|---|---|---|
| Full tensor access through a persistent kernel | [Original Experiment8](https://github.com/RikiyaT/lm_understand-logs/blob/main/exp8_math/README.md) | Avoid top-eight-entry summaries as the only weight access. Keep practice inference separately counted. |
| Targeted directions and selected columns | [Original Experiment8 edit records](https://github.com/RikiyaT/lm_understand-logs/blob/main/exp8_math/README.md) | An edit can alter a coherent direction/circuit rather than arbitrary tiny scalar nudges. No transfer guarantee to LeWAM. |
| Causal changes at several strengths, paired measurements and separate evaluation | [Actual initial Experiment8 prompt](https://github.com/RikiyaT/lm_understand-logs/blob/main/exp8_math/runs/p50c/turns/t001/prompt.txt) | Measure native robot behavior after the intervention. Activation magnitude alone is insufficient. |
| Attention-pattern access for comparing fine-tunes | [Original Experiment7](https://rikiyat.github.io/blog/weight-space-programming/) | Weights-only identification failed; attention access helped. A possible original/rich comparison tool, not proof that attention identifies causes. |
| Known faults mixed with healthy networks under blind audit | [Clinical WSP preprint](https://arxiv.org/html/2611.05341v1) | Check whether the LLM invents faults and whether it can recover a known injected one. Such checks would be our LeWAM adaptation. |
| A reusable LLM-written editor over a restricted interface | [WeightLoop](https://arxiv.org/html/2611.07319v1) | A feedback-driven program can edit a small readout while the encoder stays fixed; this is a different hypothesis from unrestricted whole-policy repair. |

Important details to retain:

- The original Experiment8 uses max effort; Experiment4 uses high. Its mathematical
  task, kernel, feedback and edit scope are different from the one-shot car prompt.
  No training, backward passes or iterative loss fitting is permitted in Experiment8.
- [OpenWSP's directional audit](https://github.com/openwsp/openwsp#questions-about-the-result)
  notes that the published selected-column coefficient is6. A coefficient1 removes
  the parallel direction; greater coefficients can reverse it. Do not describe every
  such edit as simple orthogonal removal. Evaluated rounding can also change rank.
- The clinical preprint tests433–4,801-parameter networks and reports false alarms
  on healthy networks and missed triggers. Its controlled flaws are useful experimental
  design, not evidence of reliable large-policy auditing.
- WeightLoop's deployed neural model has3.6M parameters but only128 editable output
  weights. Do not equate its full size with unrestricted LLM inspection or edit scope.

## Controls worth retaining

The [Turing WSP replication](https://www.turing.ac.uk/sites/default/files/2026-11/paper.pdf)
uses shuffled-weight controls and modified games to test whether reading/writing
depends on actual weights and rules. It cautions that recognizing a spatial layout
does not establish recovery of the complete computation. For LeWAM, semantic
mechanism claims need intervention checks beyond a persuasive explanation.

Possible LeWAM adaptations to compare: activation-derived directional edits,
norm-matched random directions at matched magnitude, simple bias changes, and
mechanical scripts using the same evidence. These are proposals, not completed
controls or new numerical gates. Discovery/selection/evaluation boundaries matter
for mechanical baselines as well as the LLM.

## Relevant ideas without demonstrated results

[Image-restoration WSP](https://arxiv.org/abs/2611.04268) proposes localizing visual
quality defects and iterating diagnosis/edit/evaluation. It explicitly calls its
claims conjectural. Keep the hypotheses as ideas; do not cite its forward budget
or anticipated quality gains as measured findings.

Small robot-controller demonstrations and closed-form interface calibration do
not establish repair of a learned15.9M-entry visual policy. A repository reproducing
saved scores or released edits also does not establish a fresh successful LLM run.

## Working priority

Inspect OpenWSP's model-independent interfaces alongside the original Experiment8
prompt. Preserve a line-by-line mapping of every LeWAM substitution and every
unimplemented capability. Reuse numerical machinery where appropriate, but keep
the task hypotheses and original/new-rich lineage explicit. No third-party code
has been installed, executed, or approved as our runtime by this source review.
