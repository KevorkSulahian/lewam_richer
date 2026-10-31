# Paired correction pipeline qualification

Four fixed FIT episodes completed. This is an engineering qualification, not a policy-learning experiment. No paid jobs or optimizer updates.

| Episode | Executed actions | Teacher pairs | Success | Handbacks | Longest command-agreement streak |
|---|---:|---:|---|---:|---:|
| demo_0 | 125 | 2 | True | 0 | 0 |
| demo_10 | 199 | 139 | True | 0 | 2 |
| demo_101 | 400 | 344 | False | 0 | 0 |
| demo_103 | 133 | 2 | True | 0 | 0 |

All **487** pairs passed independent RGB/state/post-state hashes, action alignment, intent/acknowledgment and fit-only episode checks. Teacher memory and source-reference arrays are retained. Unexecuted student proposals remain counterfactual; none is relabeled an observed failure.

Collection gate: **FAILED**. Requires at least20 pairs in2episodes and an actual handback in every intervened episode. The gate was fixed before execution.

## Interpretation and next work

The recorder works, but this does not establish a useful correction dataset or a better policy. A takeover two actions before success in demo_0 could reflect normal release; the continued student counterfactual was not executed, so neither necessity nor harm is established. Command agreement between a stochastic student and scripted teacher is not equivalent to safe handback.

On a failed collection gate, full collection, three-arm training and fresh confirmation remain unexecuted. Do not bypass the gate, change the threshold retrospectively, substitute convenient episodes or reuse these cases as a fresh qualification. Next is a versioned trigger/handback design: distinguish intended release from accidental loss, and define state-based handback evidence rather than relying only on action agreement. Validate new rules on separate fixed fit episodes before scaling.

The native paired flow-error surrogate passed finite-gradient, reference-detachment, unchanged-state and identical-candidate cancellation checks on real fit histories with synthetic candidate differences. No teacher-quality claim follows. Two earlier engineering checks failed an over-tight1e-6 equal-source scalar tolerance; observed error1.43e-6. Disabling attention fastpath did not fix it and was reverted. The final check uses64 float32 eps (7.63e-6); failed receipts remain visible. No optimizer update occurred in any attempt.

The encoder-lock study is closed with43/48 ordinary and41/48 rich; no added correction benefit. Its model remains a reference, not a license to rescore old endpoints.

[Program and objective specification](next_steps/09_PAIRED_CORRECTION_PROGRAM.md) · [Exact audit evidence](paired_collection_results/summary.json) · [Qualification contract](PAIRED_COLLECTION_QUALIFICATION_CONTRACT.json). Raw traces and pair intents/acknowledgments remain in workspace artifacts/research_v2/paired_collection_qualification_v1. Step1 paper unchanged.
