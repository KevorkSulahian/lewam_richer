# Regression repair with a known-good reference (Paper 2, step after the natural-failure study)

Status 2026-11-17. Read in order:
1. `REGRESSION_REPAIR_PLAN.md`, `REGRESSION_AUTHORIZATION.json` (pre-registration; new $50 direct-API cap, unspent).
2. `SELECTION_RULE.md` (dev selection; CF1 frozen).
3. `PANEL_L_RESULTS.md` (500 fresh starts): the regression replicates (original − rich +4.6 pp, p = 0.028); the
   closed-form head distillation CF1 does not repair it (−3.0 pp, p = 0.19); its norm-matched random control scores 0%.
4. `FAILURE_MODES.md`: most failures are never-lifted grasps; gripper-to-handle distance separates them from successes.

Code: `collect_dev.py` (rich rollouts with an original-checkpoint shadow in lockstep), `fit_distill.py` (closed-form
ridge distillation), `build_panel_L.py` (panel L registry and contract), `failure_modes.py`, `grasp_detail.py`
(saved-trace geometry; no new rollouts). Evaluation reuses `paper2_core_20261113/eval_panel.py` and `analyze_panel.py`
unchanged. Artifacts: `artifacts/research_v2/paper2_regression_dev_20261116_v1`, `paper2_panel_L_eval_20261116_v1`,
`paper2_regression_controls_20261116_v1`.

Spend so far: $0. Panel K and panel L outcomes were inspected for the failure analysis, so any edit derived from it is
confirmed on a new panel, not on K or L.
