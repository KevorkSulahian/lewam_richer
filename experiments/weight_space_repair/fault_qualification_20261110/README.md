# Fixed local fault qualification — launched10 November2026

Status: COMPLETE. See [results](RESULTS.md). User authorized execution after the disabled preparation milestone.
Inspect the completion/failure receipts before continuing; never repeat this run.
See receipt.json for the frozen off-Git plan and output paths.

Two sources: original9a4b1e29 and new FIT-rich8c489405. On each, compare clean A,
x-output-bias+0.25 B, and x-output-bias+1.0 C. Perturbations are fixed before any
new outcome. All other tensors remain unchanged. Assigning the retained original
scalar restores every tensor exactly; no duplicate inverse native episodes are
needed for this screen because clean is the exact inverse checkpoint. Existing
native restoration qualification remains separate.

Eight new factory starts, seeds1411100000–1411100007; two shared flow draws,
2411100000 and2411100001. Same starts across sources and arms; each arm has16
episodes per source. Total96 episodes. Historical initialization manifests are
excluded by physical state and RGB hashes. Old sealed8 pilot seeds stay unopened.
No editor, training, adaptation or candidate refinement. These are development
qualification data, not independent paper confirmation.

Resource caps: local GPU only,$0 paid,0API/0subscription;180s per episode,
5400s per source,10800s total. Preserve incomplete work on any failure; do not
replace starts or automatically retry. Model loading and start preparation consume
the overall cap. A timeout is incomplete, not a native task failure.

Qualification is source-specific. Four predeclared contrasts: both magnitudes on
both sources. Report paired success loss, repairs/regressions and clustered
uncertainty. Proposed descriptive screen requires all:

- Mean paired loss at least12.5 percentage points (chosen practical screen, not a
  reference-paper requirement; not an effect established by power analysis).
- Upper bound of a98.75% initialization-cluster bootstrap interval strictly below0
  (Bonferroni-style nominal allocation across4 contrasts; finite bootstrap coverage
  with8 clusters is approximate, not an exact simultaneous-coverage guarantee).
- Holm-adjusted one-sided cluster sign-flip p≤0.05 across all4 contrasts.

Flow draws are averaged within each initialization. The sign-flip reference uses
all256 sign patterns; inference assumes exchangeability/symmetry of cluster
contrasts under the null. It is not a randomized-treatment causal test and does
not prove population harmfulness.95% intervals are also reported for readability.
Qualification means passing this small fixed development screen; broader
reliability still requires independent replication. Bootstrap uses20000 draws,
seed20261110. No selection based on partial outcomes. Finish the whole grid then
retain every result, even if none qualifies. No automatic promotion to LLM calls.

The native evaluator separately writes its standard4000-replicate summaries;
the qualification decision uses the frozen20000-replicate clustered analysis
in run.py, not whichever summary looks favorable. This is a single-bias-family
screen; permutation/head-suppression families and quantitative event detectors
remain pending. Future paid work still needs a new concrete spend authorization.
