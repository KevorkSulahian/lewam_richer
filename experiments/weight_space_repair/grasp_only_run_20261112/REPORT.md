# Grasp-loss-only handback — development result, 2026-11-12

**The single frozen variant succeeds on all four original-policy development cases: two repairs and zero regressions versus the unchanged policy.** It removes only the28-action alignment-abort cutoff, retaining grasp-loss handback, the progress-aware trigger, the60-action total intervention cap and400-action episode horizon. Rich remains1/2 with no intervention on either case. This is a positive action-intervention result on deliberately exposed cases, not independent validation or a weight-space repair.

![All six development outcomes](outcomes.png)

| Source/start | Baseline reused | Prior combined reused | New variant | Teacher actions | Handback / outcome |
|---|---|---|---|---:|---|
| Original051 | Failure | Success | Success | 2 | Grasp loss at237; succeeds377 |
| Original055 | Success | Success | Success | 19 | Completes during teacher; succeeds155 |
| Original059 | Failure | Failure | Success | 60 | Total budget at225; succeeds290 |
| Original063 | Success | Success | Success | 20 | Completes during teacher; succeeds136 |
| Rich007 | Failure | Failure | Failure | 0 | No trigger; horizon400 |
| Rich030 | Success | Success | Success | 0 | No trigger; succeeds256 |

Times are completed actions; a handback at225 means policy executes the next action at zero-based index225. Original summaries: baseline2/4 → prior combined3/4 → new variant4/4. Rich remains1/2. The original two repairs are051 and059, with both previously successful controls preserved. Both same-trigger release controls failed those two cases in the prior comparison; those controls are reused, not new independent evidence.

## What changed, and what the traces establish

Five of six complete new trajectories exactly match the previous combined arm, including states, actions, images, histories, noise and chunks. Only original059 changes. Its prefix and branch state exactly match the previous combined run through193actions, where that run aborted alignment. The new variant continues until the unchanged60-action teacher limit and succeeds after policy resumes. Its entire trajectory also exactly matches the prior trigger-only059 rescue. Thus this is a measured single-policy4/4 result, not a score assembled by choosing different arms for different cases.

Grasp-loss stopping remains active: original051 hands back after2teacher actions exactly as before. No horizon or absolute teacher budget was extended, no trigger threshold was tuned during this run, and the existing release-condition geometry—including its separate28-tick condition—was unchanged. Changing the abort configuration from28 to60 removes the earlier exit because the total60-action cap is checked first.

The two repaired failures still finish after ordinary policy resumes. This supports the utility of a bounded intervention plus continuation; it does not show that the teacher alone completes insertion. It also does not establish a neural circuit, LLM localization or a realizable weight edit. No source weights changed.

## Paper implications and next step

We now have a **concrete candidate correction worth validating on new starts**. The development panel satisfies the numerical pattern of two distinct repairs, zero regressions and specificity versus the reused release control. However, these starts and outcomes informed the trigger and safeguards. That exposure prevents treating this as independent confirmation or a qualified fitting bank. The progression numbers are engineering criteria, not requirements taken from the reference paper.

The exact source/config/checkpoint identity is frozen in [CANDIDATE.json](CANDIDATE.json). Do not tune it while evaluating the next panel. Before new-start execution, freeze a separate contract with cohort size, seeds, split purpose and compute limits; exclude all known starts and demonstration initial states. Compare unchanged policy, this candidate and release at the identical new trigger. Report the full predeclared population, preservation, paired repairs/regressions, trigger coverage and late/no-intervention cases. Do not collect until a desired number of successes appears or use this exposed panel as the independent denominator. A null result or insufficient eligible failures must remain visible.

Original and retrained-rich sources should remain separate. New-start benefit evaluation is not yet measured; rich repair has not been demonstrated. Benefit observability, compatible weight targets, fitting and independent edited-policy evaluation still follow causal qualification. The candidate is a privileged controller, not a model checkpoint. The current scope ends here; no fresh-start run or fitting was launched automatically.

## Verification and accounting

Six new episodes,1,614actions,192.45seconds native run time. Worker exited0 with matching terminal/native completion status. All30new artifact hashes and247frozen input/source hashes verified. Exact baseline prefixes and two nonintervention replays passed; five complete traces match the prior combined arm, and059matches its prior branch through the old abort. Its additional exact match to the prior trigger-only rescue was independently checked. All post-stop commands equal current clipped policy commands and no stopped teacher rearms. All model tensors remain unchanged.

166scoped tests passed before launch, including continuing beyond28, stopping at60 and retaining grasp-loss exit after28. The final figure was visually inspected.0API calls,0subscription calls,$0paid compute,0weight edits. Historical original034 remains unknown and unretried. Rich is the retrained checkpoint, not deleted Paper1 D. Exact asset identity is in the contract.

[Plan](PLAN.md), [contract](LOCAL_CONTRACT.json), [results](results.json), [closeout](closeout.json). Large artifacts are under `artifacts/research_v2/grasp_only_comparison_20261112_v1/`; logs, source archive and terminal receipts are in sibling `_preparation/`. Reproduce the readback with:

```bash
PYTHONPATH=.:experiments/weight_space_repair ../artifacts/research_v2/native_runtime/bin/python experiments/weight_space_repair/grasp_only_run_20261112/analyze.py
```

Scope complete; no retries, additional variants or scored reruns are queued.
