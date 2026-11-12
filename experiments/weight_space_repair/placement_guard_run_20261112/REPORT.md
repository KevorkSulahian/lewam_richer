# Native placement-guard comparison — complete, 2026-11-12

The combined trigger/teacher change improves the selected original-policy cases from2/4 baseline successes to3/4, with one repair and no regressions. The old oracle was1/4 with two regressions. This is a useful **exposed-case development result**, not independent generalization, LLM repair or a weight-space edit. Rich has no repairs. The experiment also identifies a tradeoff: stopping on grasp loss helps one case, while the28-action alignment timeout removes a rescue on another.

## All outcomes

S = native success; F = failure at the400-action horizon. Historical baseline and old-oracle columns are reused references. Asterisk means the new arm executed no teacher actions and exactly reproduced baseline.

| Source/start | Baseline reused | Old oracle reused | Trigger only | Teacher only | Combined | Release at new trigger |
|---|---|---|---|---|---|---|
| Original051 | F | S | F | S | S | F |
| Original055 | S | F | S | F | S | F |
| Original059 | F | F | S | F | F | F |
| Original063 | S | F | S | S | S | S |
| Rich007 | F | F | F* | F | F* | F* |
| Rich030 | S | S | S* | S | S* | S* |

![All six exposed cases and comparison arms](outcomes.png)

| Original cases only | Successes | Repairs vs baseline | Regressions vs baseline |
|---|---:|---|---|
| Baseline | 2/4 | — | — |
| Old oracle | 1/4 | 051 | 055,063 |
| Trigger only | 3/4 | 059 | None |
| Teacher only | 2/4 | 051 | 055 |
| Combined | 3/4 | 051 | None |
| Release at new trigger | 1/4 | None | 055 |

All new rich arms remain1/2 with no repairs or regressions. The new trigger never activates on rich007 or030. This is preservation by nonintervention, not evidence of successful rich repair. Teacher-only acts for just2steps on rich007 at its old398 trigger and cannot establish a full-horizon rescue opportunity. Rich030 succeeds after18teacher actions, preserving an already-successful baseline.

## What the separated changes establish

**Timing improves preservation on055 and063.** The new trigger moves intervention from116→136 on055 and112→116 on063. Both trigger-only and combined preserve success. Unlike the old oracle, their teachers actually reach release:055 uses8alignment+11release actions and succeeds at155;063 uses11alignment+9release actions and succeeds at136. Merely opening at the new trigger still fails055, so the full intervention is not interchangeable with release-only there.

**Grasp-loss handback matters on051.** At the new trigger235, trigger-only spends60alignment actions and fails. Combined executes2alignment actions, detects grasp loss and returns control at237; ordinary policy continuation eventually succeeds at377. Saved traces are exactly identical through237actions, including the state at the switch, and the commands then differ. This isolates the implemented handback decision within this paired branch. It does not show a standalone teacher insertion or that the same handback will generalize. At the old trigger200, teacher-only hands back after10actions and succeeds at251, compared with the reused old oracle's327.

**The28-action alignment timeout is harmful on059 in this comparison.** Trigger-only and combined both begin at165. Their trajectories and branch states are exact through193actions. Combined then hits the28-action alignment budget and returns to policy; it fails. Trigger-only continues to60teacher actions, returns at225, and succeeds at290. At the timeout, horizontal error is23.45mm and angular error0.170rad, so the old release conditions still fail (limits12mm and0.15rad). The distance-or-ticks condition is true. No threshold was changed after inspecting these values. Longer alignment did not itself reach release; the successful outcome still occurs after policy resumption.

These paired switch checks are in [branch_comparison.json](branch_comparison.json). They support a causal behavioral comparison of these deterministic intervention branches. They do not locate a neural circuit or establish that greater alignment duration is generally safe. Teacher-only still harms055, so stopping earlier is not universally protective either.

## What this means for Paper2

The earlier audit led to a concrete, testable modification, and the native comparison confirms that timing and handback can change preservation and rescue differently. We now have a better development controller on these original-policy cases, plus evidence explaining why a single generic safeguard is insufficient.

The combined arm has only one repaired failure, not two, and these starts informed the design. Do not merge the trigger-only repair059 with the combined repair051 and call it4/4. No single tested new arm achieved4/4. Do not pool these selected rates with the127-baseline screen, call the rich noninterventions repairs, or reuse this panel as independent evaluation.

This milestone changes action execution using privileged simulator information. Model weights remain unchanged. Benefit observability, a realizable weight-edit target, actual weight compilation and independent edited-policy evaluation remain unmeasured/unrun. The project's minimum repeated-repair progression rule is not met by a single arm here; the numerical rule is an engineering choice, not a reference-paper requirement. No LLM or API was used.

## Next proposed step

Separate **grasp-loss stopping** from **alignment timeout** rather than treating them as one safeguard. A concrete next candidate is the new trigger plus grasp-loss handback, retaining the existing absolute60-action teacher cap but omitting the28-action alignment cutoff. This is motivated by the opposite paired effects on051 and059, not yet a measured result. Do not predict its score by splicing these runs together.

Freeze that variant and its controls before a new bounded study. Familiar-case engineering qualification must remain labelled exposed, followed by a separately frozen new-start panel with preservation controls and adequate failure/opportunity coverage. Keep both current3/4 arms and all negative results visible. Only a qualified correction with sufficient benefit-label coverage should advance toward weight fitting. No follow-up run or threshold search is automatically queued by this completed scope.

## Execution and verification

- 28new native episodes:4explicit adapter qualification checks (two exact baseline replays and two instrumented legacy-teacher equivalence checks), then24comparison episodes. Qualification succeeded for both sources before comparisons began. Replays establish equivalence, not additional independent samples.
- 8,486executed actions;908.999seconds measured run time (about15.15minutes). Detached worker exited0 with matching terminal/native completion status.
- 140new artifact hashes and all210frozen input/source hashes verified. Readback rechecked exact baseline/no-intervention trajectories, intervention prefixes and legacy trace equivalence. Guarded stop histories never rearmed, and every post-stop action exactly matched the current clipped policy command. Two additional cross-arm prefix/state checks locate the051/059 handback divergences.
- 164scoped tests passed before launch. Final comparison figure was visually inspected; outcomes and nonintervention labels agree with source receipts.
- 0API calls,0subscription calls,$0paid compute,0weight edits,0independent final-evaluation episodes. Native local GPU/rendering execution succeeded. Historical original034 remains unknown and unretried.

Original checkpoint SHA `9a4b1e2971ef8009336af3e9787d6c013a34e847f8ad46ab6ccaa2ab228d32ae`; retrained rich SHA `8c48940543f57b38673aefd4a44feb296483ddb8a8c0744c91f425f6fa99d7ad`. Rich is not the deleted Paper1 D checkpoint. All model tensors were verified unchanged after each phase.

Reproduce readback from the checkout:

```bash
PYTHONPATH=.:experiments/weight_space_repair ../artifacts/research_v2/native_runtime/bin/python experiments/weight_space_repair/placement_guard_run_20261112/analyze.py
```

[Plan](PLAN.md), [frozen contract](LOCAL_CONTRACT.json), [results](results.json), [launch receipt](launch_receipt.json), [closeout manifest](closeout.json). Bulky traces are outside Git at `artifacts/research_v2/placement_guard_comparison_20261112_v1/`; archived source, logs and terminal receipts are in sibling `_preparation/`. The run is complete and its execution scope is closed; never relaunch it as pending work.
