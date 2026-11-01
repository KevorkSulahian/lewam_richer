# Correction-weight readiness

Spatial screen closeout is complete: results45/45/43/44, failed original screen, no ongoing spatial work. The rebuilt11-page working paper was reviewed visually; frozen original remains unchanged.

The new scope is one encoder-locked correction-weight0.1 fit and48-case evaluation against preserved ordinary43/48 and unit-weight41/48 controls. Original control checkpoints, source encoder states, contract identities, common recipe and input hashes were verified. No controls are rerun.

Validation passed:287 lightweight tests with24 dependency skips;3 native targeted tests. New tests verify exact unit-weight model/optimizer/metrics parity, ordinary-only invariance, the intended pre-clipping gradient mixture, failed-fit blocking of evaluation, and duplicate-launch rejection. A real-fit native preflight performed6 disposable updates (2old,2new-unit,2new-low); unit-weight model/optimizer/metrics matched exactly, low-weight updates differed and every source encoder tensor remained unchanged. No research endpoint was retained and no simulator actions occurred. Two-update timings1.224s/0.459s/0.319s include startup/warmup and are not a full-run estimate.

Progress monitoring uses the already service-tested nonfatal WSL GPU lookup. Stale progress and bounded elapsed time stop dependent work; no automatic retry. Sleep inhibition remains unavailable. Paid cap$0. One independent finisher audits outcomes, applies the frozen screen, updates the paper/roadmap, compiles and commits/pushes. Any reporting failure preserves results without repeating training/evaluation; visual PDF review is separately recorded.

[Contract](CORRECTIVE_WEIGHT_CONTRACT.json) · [Native preflight](CORRECTIVE_WEIGHT_PREFLIGHT.json) · [Plan](next_steps/12_ENCODER_LOCKED_CORRECTIVE_WEIGHT.md). Live state: workspace artifacts/research_v2/corrective_weight_execution_v1 and corrective_weight_supervisor_v1.
