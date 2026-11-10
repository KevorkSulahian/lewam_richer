# Independent rich-bias calibration

All32 episodes completed on8 fresh locked initializations, one shared flow draw
per initialization, in761.57 seconds. Local GPU only;0 API/subscription calls and
$0 paid compute. Contract, result, source and input hashes verified at readback.
No patch tuning, replacement starts or retries. Old sealed paper-pilot8 seeds
remain unopened. Raw artifacts: artifacts/research_v2/calibration_independent_20261110_v1.

| Fixed condition | Successes |
|---|---:|
| A: rich with injected x bias | 7/8 |
| B: fixed LLM median-bias edit | 6/8 |
| C: clean rich / exact inverse | 5/8 |
| D: matched-size bias edit on coordinate5 | 4/8 |

Primary contrast B−A:−12.5 percentage points; one paired failure repaired,
two successes regressed. Preservation5/7. Paired initialization bootstrap95%
interval:[−50,+25] percentage points,4000 replicates,seed20261110. Small sample
and wide uncertainty prevent a strong population claim.

The positive practice result1/4→3/4 did not replicate on this independent panel.
The deliberate injected bias was also not consistently damaging: the clean model
scored5/8 versus7/8 with injection. Thus “injected perturbation” is the justified
term across distributions; “behaviorally damaging fault” is practice-specific.
The LLM localized our perturbed coordinate and changed behavior, but the experiment
does not establish general repair, clean-value recovery, or a robust grasp mechanism.
The edit scored above clean and the single random-coordinate control descriptively;
these secondary comparisons do not override the frozen primary contrast. One
control is insufficient to estimate a random-edit distribution.

The evaluator automatically reports comparisons against armD because it supports
other six-arm protocols. Here D means a matched-coordinate control, not the rich
fine-tuning arm from the broader paper. Interpret labels using this report.
This remains development-stage independent calibration, not full six-arm paper
confirmation. No further run is authorized by remaining budget.

Next: review the failed transfer and perturbation qualification; preregister any
larger replication or alternative perturbation family before new outcomes. Keep
this panel exposed and never tune on it while calling it independent confirmation.
