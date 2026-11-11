# Prepared follow-up protocols — disabled

2026-11-11. Preparation only: no new API, simulator, training or paid execution is authorized. These are our exploratory design choices, not numerical gates from Weight-Space Programming. Source checkpoints remain original `9a4b1e29…` and retrained rich `8c489405…`; the latter is not the deleted Paper 1 D checkpoint.

## 3. Bounded causal transport intervention

Hypothesis: attenuating commanded lateral transport can reduce grasp loss in some failures. The phase audit weakens the observational justification; this is a falsification experiment, not a known repair.

Use all 16 exposed discovery starts for each source. Trigger at the first pre-action time with three preceding grasp-proxy samples, latest nut rise at least 4 cm, nut–peg XY distance at least 6 cm, and not on peg. This depends only on past/current state, never future loss. It is privileged simulator evidence, not an RGB deployment trigger. Saved data have 15 eligible cases per source; case 011 is excluded with an explicit reason, never replaced.

Four arms for every eligible source/start: unchanged, XY command multiplier 0.5, XY multiplier 1.5, and Z multiplier 0.5. The Z arm is an axis control, not a norm-matched control. Apply to the next 20 executed actions in raw command units before final clipping; leave other coordinates unchanged. This changes commands, not physical time. Record pre/post-clip commands and clipping incidence. Preserve native 400-action horizon; slowing can induce timeout and horizons must not be extended after observing results.

Proposed bound: 120 episodes, 48,000 executed actions, 180 seconds per episode and 6 hours total; zero API calls and zero paid compute. These limits require a fresh concrete execution authorization. A native adapter and frozen executable/hash manifest must be completed before launch; this document is not an executable run contract.

Restore the same initial simulator state, policy buffers and flow RNG for each arm. Require full unchanged replay equality and exact prefixes before intervention. Stop on mismatch; preserve the failure with no automatic retry. Do not select a favorable subset or tune multipliers after outcomes.

Primary report: paired native-success repairs and regressions, per source, attenuation versus unchanged. Report all 120 outcomes, grasp-loss timing, placement and timeout, converse and axis controls, plus success preservation. Grasp-proxy delay alone is not task repair. Small, outcome-conditioned discovery data cannot establish generalization. Proceed to FIT target acquisition only if effects recur across distinct failure starts and preservation/control comparisons support the proposed mechanism; otherwise retain a negative result and stop. No automatic compilation on a favorable single case.

## 4. FIT compilation and independent evaluation

Prepare a new eligible FIT-only target manifest; none of these exposed discovery corrections are training targets. Freeze split/start locks, source hashes, camera/order/normalization, phase semantics, selected support and preservation examples before fitting. Missing FIT provenance or a useful causal effect keeps this stage disabled.

A command correction is not directly an action-head flow-velocity target. For last Euler step with N steps, normalized output q = q_before + v/N, compute raw a = std*q + mean and desired a' by the same pre-clip command transform. Set q'=(a'-mean)/std and v'=v+N*(q'-q). This identity is only for the fixed last-step input. Earlier steps should receive zero correction targets; a shared weight edit can nevertheless change them, so replay the entire flow and verify off-target preservation. Check the actual model integrator before adopting this construction. Final clipping and chunk-prefix execution must match the causal adapter exactly.

Use the existing FIT-only regularized affine target compiler and checkpoint materializer after target eligibility validation. Restrict initial support to action output X/Y rows (386 scalars if the actual feature width is 192, verified from checkpoint); do not enlarge support after unfavorable evaluation. Privileged phase labels can supervise target collection but the deployed patch must act using available model features. Failure to distinguish phase in those features is a legitimate compilation failure.

Compare unchanged, simple bias calibration, compiled patch and a matched control under the same evaluation conditions. Direct LLM editing is a separate arm requiring fresh direct-API authorization and a spend cap; never silently use subscription. Freeze candidate selection using FIT/allowed validation, then evaluate on locked independent starts exactly once. Report every outcome, repair/regression counts, bootstrap uncertainty grouped by physical start, all failed gates, and parameter/activation changes. Offline target MSE is not native success, mechanistic interpretation or world-model repair.

Before execution: native adapter, source archive, split/target manifest, concrete independent panel size and budget, validation selection rule, and execution authorization remain required. No jobs are queued.

## Complete-feedback condition

New entry point: `python -m weight_space_repair.calibration_live_v2` with repository/package PYTHONPATH and a newly frozen contract declaring `feedback_protocol: complete_outcomes_v1`. The launcher is direct-API only. Old archived drivers and prompts remain unchanged. Every requested native rollout outcome and paired repair/regression count must fit; otherwise stop instead of truncating. The integrated mocked transport test exercises delivery into the next model payload. This is not yet live-API validation and does not retroactively repair earlier sessions.
