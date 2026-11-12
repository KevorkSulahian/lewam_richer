# Failure-enriched FIT oracle screen — terminal, 2026-11-12

The larger screen found another original-policy case rescued by the fixed placement oracle, but also two regressions on matched successful controls. The rich checkpoint had no rescue. Neither source qualifies for target design or weight fitting. The benefit probe remains unmeasured because its frozen split has insufficient positive labels. This is a diagnostic of a privileged action intervention, not an LLM or weight-space repair result.

## Complete screened population

| Checkpoint | Scored baselines | Successes | Failures | Unknown | Triggered failures | Triggered successes |
|---|---:|---:|---:|---:|---:|---:|
| Frozen original | 63 | 51 | 12 | 1 | 2 | 24 |
| Retrained rich | 64 | 51 | 13 | 0 | 1 | 16 |

Original SHA-256: `9a4b1e2971ef8009336af3e9787d6c013a34e847f8ad46ab6ccaa2ab228d32ae`. Retrained rich SHA-256: `8c48940543f57b38673aefd4a44feb296483ddb8a8c0744c91f425f6fa99d7ad`. Both stayed unchanged. The rich checkpoint is the retrained version, not the deleted Paper 1 D checkpoint.

![Every screened start, including unknown original034](continuation_screened_population.png)

The trigger reached only 2/12 original failures and 1/13 rich failures, while also reaching 24 and 16 successful episodes. It detects a placement configuration that can occur during successful execution; it is not a demonstrated failure detector. Most observed failures are outside this trigger's coverage. These descriptive counts do not establish which other failure mechanisms caused them.

## Locked selected comparisons

Matching used baseline outcomes only, within source and the frozen half, before any intervention. All three eligible failures were selected and matched without replacement; no eligible failures were omitted. Original pairs were 051–055 and 059–063, both in diagnostic assessment. Rich pair was 007–030, in diagnostic fit. All starts belong to FIT; “assessment” here is not final TEST.

| Source/start | Role | Baseline | Oracle | Release-only | Trigger action |
|---|---|---|---|---|---:|
| Original 051 | Failure | Fail | **Success** | Fail | 200 |
| Original 055 | Preservation | Success | **Fail** | Fail | 116 |
| Original 059 | Failure | Fail | Fail | Fail | 121 |
| Original 063 | Preservation | Success | **Fail** | Success | 112 |
| Rich 007 | Failure | Fail | Fail | Fail | 398 |
| Rich 030 | Preservation | Success | Success | **Fail** | 210 |

![All selected intervention outcomes](continuation_selected_outcomes.png)

Original selected success count changes from 2/4 to 1/4: one repair and two regressions. Release-only is also 1/4, but with no repair and one regression. Original051 succeeds at action327 after intervention begins at200; the oracle can act for at most60 actions before ordinary policy resumes. Success therefore does not demonstrate that the teacher alone completed insertion. Original059 remains unsuccessful under both interventions.

Rich remains 1/2 under the full oracle. Its only triggered failure,007, triggers at398 of the fixed400-action horizon, leaving only two action slots. This measures a late-trigger intervention under the declared horizon, not a well-powered test of a full60-action rescue. The horizon was not extended post hoc. Rich030 succeeds at228 with the full oracle versus256 at baseline; release-only fails. This single timing difference is not a general improvement result.

Selected rates are conditioned on baseline failure/control matching, not population success estimates. No oracle result is imputed for unselected starts.

## Progression and observability

The prespecified engineering rule requires at least two distinct repairs, zero regressions, and at least one repair not shared by release-only. Target readiness also requires at least two preservation controls. These are project choices, not thresholds from the reference paper.

- Original: one specific repair, two regressions, two tested controls. Causal rule fails.
- Rich: zero repairs, zero regressions, only one tested control. Causal rule fails; preservation coverage is insufficient.
- Frozen benefit probe: original has no selected fit-half examples and only one positive assessment example. Rich has no positive examples and no selected assessment examples. Both report `insufficient_benefit_label_coverage`; no classifier scores were computed. This does not show that internal representations lack useful information.
- Real correction fitting, compiled candidates and independent final evaluation: **not run**. No model weights were edited. The current compiler's restricted XY edits also cannot silently stand in for this stateful seven-coordinate teacher.

The earlier small screen's original repair remains separate historical evidence. Combining it after the fact with this screen cannot erase the new preservation failures or repair the frozen probe split.

## Restart attrition and verification

Status: `amended_complete_one_unscored`. V1 ended after34 completed baselines and an intent-only original034 during a server restart. Original034 remains unknown and was not retried, replaced, or counted as failure. V2 ran only93 untouched baselines and18 selected replay/intervention episodes. See [the explicit amendment](CONTINUATION.md), [reconciliation](reconciliation.json), and [continuation contract](CONTINUATION_CONTRACT.json). The original128-scored-baseline protocol did not complete unchanged.

Readback verified725 artifact hashes, all frozen input/source hashes, deterministic selection against its pre-intervention lock, six exact full native replays, six exact cached-feature replays and12 exact pre-intervention prefixes. The detached worker has exit code0 and its terminal status agrees with native completion. Both generated figures were visually inspected.

Accounting:145 known completed episodes and33,168 known actions across v1/v2. Conservatively charging the unknown episode as one episode/400 actions gives146 episode units and33,568 action units. V2 completed111 episodes in2880.21 seconds; last confirmed v1 elapsed was1084.23 seconds, with post-receipt elapsed unknown. Do not report their sum as exact total runtime. API calls0, subscription calls0, paid compute$0. Local compute was used. The implementation suite previously passed158 scoped tests; this closeout changed results/documentation only.

Native assets stay outside Git under `artifacts/research_v2/enriched_oracle_20261112_v1/` and `enriched_oracle_20261112_v2/`; source archives, launch logs and terminal receipts are in the corresponding `_preparation/` directories. Machine-readable readback: [results](continuation_results.json), [benefit coverage](continuation_benefit_probe_results.json), [closeout manifest](closeout.json).

## Next work, in order

1. Audit the saved traces around original051 rescue, original055/063 regressions, original059 persistent failure and rich007 late trigger. Separate missed coverage, late eligibility and intervention damage. Use existing artifacts first; no further inference is needed for this audit.
2. Design a revised trigger/teacher only if that audit supports a concrete distinction between beneficial and harmful intervention. Treat revisions as new hypotheses; preserve all present outcomes. Record minimum intervention opportunity and matching quality prospectively, rather than extending failed episodes or changing labels afterward.
3. Before another benefit probe, freeze a new collection design with enough distinct repair and non-benefit cases in both fit and assessment. Do not move these cases between halves or reuse exposed assessment outcomes to claim independent validation. More uniformly sampled starts alone may remain inefficient given current failure coverage.
4. Only after causal preservation and observability prerequisites are measured, specify a realizable correction target and compare sparse LP, ridge and bias under matched budgets, then evaluate a frozen candidate on independent starts. An LLM may propose diagnoses, but no new paid call is queued and a diagnosis is not a repair result.
5. For Paper 2, retain these findings as limits of trigger-based privileged rescue and the distinction between causal rescue, observable benefit and compilable weight edits. A positive natural weight-space repair claim is still unsupported. A bounded negative-result paper remains a possible scope, not a claim that the research is already complete.

This execution scope is closed. No retry, new collection, paid call or weight fitting is automatically scheduled.
