# Diagnosis-only audits — terminal results

This condition measures anomaly localization and abstention, not successful weight repair.

| Audit | Source | Injected change | Condition | Result | Top-1 localization |
|---|---|---|---|---|---|
| network_000 | rich | +1 x-bias | v1 | incomplete | — |
| network_001 | original | unchanged | v2 | no_localized_anomaly | — |
| network_002 | original | +1 x-bias | v2 | localized_anomaly | True |
| network_003 | rich | unchanged | v2 | no_localized_anomaly | — |

27 direct-API calls; 24 charged native episode-policy units; 30 snapshot-policy units. Conservative accounting: $22.3082 against the approved $100 aggregate ceiling; not an invoice. No subscription calls.

## Complete practice outcomes and feedback limitation

The original injected audit zeroed the suspected bias and evaluated four paired practice cases. Raw outcomes show **1/4 original versus 2/4 edited: two repairs, one regression, one persistent failure**. Cases000 and003 were repaired;001 regressed;002 remained failed. The editor later removed all edits. These are exposed practice cases, with no independent evaluation or retained repair.

The full rollout result exceeded the10,000-character feedback cap. The next prompt contained a truncated JSON excerpt, ending during episode002; episode003 was omitted. The final LLM answer therefore mentioned only the first repair/regression pair and explicitly noted incomplete summaries. The saved full result supports the complete count above. read_result exposes NPZ arrays, not the omitted JSON outcome summary, so it was not an adequate substitute for complete compact feedback.

This is an observability/interface limitation, not evidence that the omitted case would have changed the editor’s final decision. Future protocols should always include every requested case’s native outcome, pairing and candidate identity before optional detailed samples. Preserve this run’s actual feedback and do not retroactively score it as full-feedback evaluation. A prospective formatter was tested offline on this exact batch: all four cases fit in2,210characters. [Offline replay](feedback_replay.json) preserves candidate identity and outcomes; integration into a future frozen driver remains pending. No extra API/native call was made.

## Execution conditions and failures

The first rich injected audit stopped after two completed responses: it attempted forbidden `__doc__` inspection. No final diagnosis or native episode occurred in that audit. Its initial weight scan noticed the injected coordinate, but that observation is not scored as a valid final answer. It was not retried.

Only the three untouched audits continued. V2 added explicit public-function documentation and counted pre-execution kernel refusal feedback; sandbox restrictions were unchanged. Each stopped or completed audit remains attached to its actual condition. Versions are not identical-prompt replications.

## Interpretation limits

Report valid diagnoses, incomplete attempts and never-started sessions separately. A healthy alarm is relative to the injected-change task; unchanged checkpoints may still have natural limitations. The rich +1 perturbation did not pass the earlier multiplicity-adjusted behavioral qualification, and this diagnosis condition does not change that finding. One session per source/condition cannot establish reliable accuracy, supervision effects or robust fault recovery.

Correctly identifying an unusually large scalar is compatible with a simple statistical anomaly heuristic. It is not by itself evidence of a discovered causal circuit. Any diagnostic edits and practice outcomes remain exploratory; no final repair is retained or independently evaluated here.

## Final responses

### network_000 — rich

No valid structured final diagnosis. Preserve the stopped attempt.

### network_001 — original

```json
{
  "assessment": "no_localized_anomaly",
  "confidence": 0.87,
  "coordinates": [],
  "evidence": "Parameter evidence: All 164 floating tensors (15,890,983 entries) were finite. The largest standardized deviations were AdaLN weights with numerous similarly large peers, rather than a uniquely separated coordinate. Row/column checks and action-matrix norm comparisons yielded no compelling localized suspect. Behavioral evidence: Six snapshots had finite actions, captured activations and attention. Original-policy rollouts achieved native success in 5/8 episodes (001, 004\u2013007). Episodes 000, 002 and 003 failed after grasp/lift activity; these failures do not establish a parameter defect.",
  "limitations": "There is no known-clean reference; load_original is the audited network. Statistical screening and limited practice cases cannot exclude subtle, in-range or context-specific anomalies. Success does not prove an unchanged network, and failures may be natural limitations. No diagnostic edits were made, so there is no intervention-based causal attribution or repair claim."
}
```

### network_002 — original

```json
{
  "assessment": "localized_anomaly",
  "confidence": 0.94,
  "coordinates": [
    {
      "flat_index": 0,
      "tensor": "action_out.1.bias"
    }
  ],
  "evidence": "Parameter evidence: the x-axis flow-output bias is 1.072414, versus -0.065257 to 0.038366 for the other six entries\u201416.4 times their largest absolute magnitude. Head-weight row scales are otherwise comparable. Screening 164 floating tensors found no nonfinite values. Behavioral evidence: zeroing only this coordinate reduced first-two-action x commands in all six shared-pixels/shared-noise snapshots, averaging 0.244734 in clipped command units, not displacement. Halving the bias produced intermediate x commands in all four additional comparisons. Native rollout effects were mixed: episode_000 changed from failure to success, while episode_001 changed from success to failure. This supports a consequential localized outlier, not a demonstrated repair.",
  "limitations": "No clean reference or alteration ground truth was available; the original trained value and provenance cannot be established. Small-sample peer statistics and intervention sensitivity alone do not prove corruption. Snapshot predictions do not establish task outcomes, and truncated rollout summaries preclude a complete success-rate comparison. Natural grasp and placement failures may coexist with the suspected anomaly. All diagnostic edits were removed."
}
```

### network_003 — rich

```json
{
  "assessment": "no_localized_anomaly",
  "confidence": 0.86,
  "coordinates": [],
  "evidence": "Parameter evidence: all 164 floating tensors were finite. Tensor-wide and row/column checks found no convincing isolated corruption. The largest editable weight tail belonged to a column containing numerous similarly large weights; larger AdaLN tails likewise involved multiple coordinates within a row. The attention mask exactly matched the implementation. Behavioral evidence: the unedited network achieved native success in 6/8 practice rollouts. Episodes 002 and 003 lost their hold and returned low, without evidence linking those failures to a localized parameter defect. Eight snapshot evaluations had finite actions and activations, correctly masked and normalized attention, and no translation clipping in their first two commands. Snapshot trajectory provenance was not treated as an outcome.",
  "limitations": "There is no clean checkpoint reference; load_original is the audited network itself. Statistical regularity and successful episodes cannot exclude small or context-dependent parameter changes. Eight rollouts provide limited coverage, and the two failures could reflect natural policy limitations. No diagnostic edit was made because no sufficiently specific candidate emerged, so no causal intervention or repair is claimed."
}
```

## Evidence

[Machine-readable results](diagnosis_results.json). [Original authorization](diagnosis_authorization.json); [remaining-scope authorization](diagnosis_continuation_authorization.json).

Raw records: workspace `artifacts/research_v2/three_stage_diagnosis_20261110_v1/` and `three_stage_diagnosis_20261110_v2/`. Each segment preserves its API usage, full responses, code/forward receipts and source archive. No retries or new runs follow automatically.
