# Incremental action information — development exploration complete

**2026-10-28 scope clarification:** these pooled scores include frozen-policy
prefixes: 277 of 444 development rows precede correction takeover. Action values
and scores are unchanged. The [post-takeover and transition breakdown](ACTION_TRANSITION_REPORT.md)
finds a smaller, uncertain benefit against matched ridge/persistence on the 167
actual corrective rows. Use that breakdown when assessing corrective learning.

**Visual representations add useful predictive information when previous action
is included.** The best combined probe achieved **0.0895** normalized action MSE,
versus **0.1605** for persistence and **0.1236** for the best learned previous-action
control. This is **44.2%** and **27.6%** lower error, respectively. It improved on
the learned control in **21 of 24 development episodes**.

These are development-selected, one-step readout results, not fresh audit results
or improved robot/task success. They revise the earlier interpretation: poor
visual-only performance relative to persistence does not establish that the
representation lacks action-relevant information beyond temporal continuity.

![Development action-error comparison](incremental_action_evidence/incremental_action_comparison.png)

## Matched comparisons

| Input and readout | Development normalized MSE | Interpretation |
|---|---:|---|
| Repeat previous action | 0.1605 | Persistence baseline |
| Previous action only, residual ridge | 0.1473 | Same readout family and objective as the best visual combination |
| Previous action only, absolute-action MLP | 0.1236 | Best learned history-only control among the declared candidates |
| Previous action + transformer 0, residual ridge | **0.0895** | Best visual combination, selected on development |
| Previous action + privileged state, residual ridge | 0.0965 | Diagnostic simulator input; not deployable evidence |

The visual combination lowers error **39.2%** relative to the matched residual
ridge history-only control. The episode-paired descriptive bootstrap interval
for that error reduction is [0.0494, 0.0667]. Against the best learned history-only
control, it is [0.0200, 0.0494]. Neither interval adjusts for development selection,
multiple comparisons, source-model uncertainty or probe fitting uncertainty;
they are not confirmatory significance claims.

![Layer comparisons with and without a residual target](incremental_action_evidence/incremental_action_layers.png)

Projected latents and transformer features work well with previous action in this
comparison. The latent residual ridge score is 0.0908, close to transformer 0's
0.0895. This does not establish that transformer 0 is intrinsically better.
Higher-dimensional keypoint maps and trunk grids do not win this action readout;
their earlier geometry/stage advantage is not a reason to expand the policy yet.

## Protocol and limits

- Reused the SHA-verified corrective-action cache; no extraction was repeated.
- Fit: **1,356 windows, 113 corrective cases, 68 source episodes**. Development:
  **444 windows, 37 cases, 24 source episodes**. Four of the original 72 fitting
  episodes have no successful corrections in this cache. Audit rows were excluded
  before normalization, fitting, selection and scoring; **zero audit rows scored**.
- Compared previous action alone and its concatenation with each of 11 cached
  representations, including separately labeled privileged state.
- Each input used absolute-action and residual-action objectives. The residual
  target is current minus previous action; predictions add previous action back.
  All reported errors use the **same fit-only absolute-action standard deviations**,
  then average equally across source episodes.
- Ridge strengths: 1, 10, 100, selected on development. Nonlinear probe: fixed
  64-unit tanh MLP, 200 full-batch Adam epochs, seed 7, learning rate 0.01.
  All 48 family/objective/input results and the ridge candidate scores are retained.
- Core computation took **9.24 seconds locally**. Zero cloud jobs, simulator
  actions, policy optimizer updates or scored rollouts. Readout fitting did occur.
- Previous actions are recorded controller actions. A deployed learner receives
  its own executed actions, which can differ; robustness to that distribution
  shift remains unmeasured. These targets are current 7D actions, not full chunks.
- Selection and measurement use the same development episodes. The old audit
  results remain unchanged, and all source groups may have been seen in source
  pretraining. No universal bottleneck or causal claim follows.

## Next steps, in order

1. **Locate the gain and the remaining errors.** Use fixed fit/development
   definitions for corrective onset, grasp/lift/placement transitions and smooth
   segments. Compare the 131 shared-success and 59 progress-only source populations,
   retaining episode grouping and reporting small-group support. This determines
   whether gains cover difficult decisions or mainly smooth continuation.
2. **Stress action-history dependence.** Predeclare missing, delayed and bounded
   perturbed previous-action inputs, with perturbation scales derived from fitting
   data. Measure degradation without changing the selected representation. This
   tests reliance on ideal teacher history before integrating it into a policy.
3. **Complete the component-gradient diagnostic.** On fixed TRAIN minibatches and
   matched flow noise, measure ordinary-action, corrective-action, dynamics and
   auxiliary-gradient norms/cosines by encoder and transformer block. Keep policy
   weights fixed; do not interpret cosine alone as causal task interference.
4. **Prepare one bounded matched policy comparison.** If transition and robustness
   checks support it, prioritize previous-executed-action conditioning and/or an
   action-change target while retaining the LeWAM core. Separate those two changes
   with ablations. Every architecture needs ordinary and rich-supervision arms
   with identical deployment inputs, training budgets and seeds, plus the frozen
   reference. Ensure reset and action-chunk execution maintain causal history.
5. **Confirm only after development screening.** Freeze the selected method,
   then use fresh locked evaluation and multiple training seeds. Reuse no audit
   outcomes for tuning. Tool Hang replication follows a reproducible Square gain.

Bigger architectures and encoder swaps remain in the broader roadmap, but this
result prioritizes making existing visual information usable with action history.
Paid compute remains on hold; local saved-data work can continue.

## Reproduction and validation

[Frozen run contract](incremental_action_evidence/contract.json) ·
[All results](incremental_action_evidence/results.json) ·
[Comparison CSV](incremental_action_evidence/all_results.csv) ·
[Validation and hashes](incremental_action_evidence/validation.json)

Runner: `scripts/rich/incremental_action_probes.py`. Figures:
`scripts/rich/report_incremental_actions.py`. Working evidence is under
`artifacts/research_v2/incremental_action_v1/`; final rendered figures are under
`incremental_action_report_v3/`. Earlier figure renderings remain preserved.
The completed probes must not be rerun as pending work.

The explicit rich-supervision suite passed **249 tests with 10 documented skips**.
New synthetic checks verify an incremental signal, common absolute/residual error
scaling, rejection of audit rows and alignment guards. The frozen-paper audit
passed. Figures were visually inspected and the layer-plot legend was moved to
avoid covering points; the numerical analysis was not rerun.
