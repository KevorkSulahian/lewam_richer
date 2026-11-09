# Calibration format fix — 10 November 2026

Implemented and verified; no new model calls, simulator actions, training or paid jobs.

The live session driver now enables the schema-checked JSON-fence alias only when a new contract explicitly sets `allow_json_forward: true`. Calibration prompt activation carries that same switch and supplies a literal `forward` block example. The old default remains strict, preserving the interpretation of the stopped first attempt.

The alias accepts only the forward request schema. It rejects duplicate JSON keys, unsupported fields, repeated case IDs, invalid kinds/models and incompatible attention requests. The existing guarded service still enforces case eligibility, partition exclusion, counted budgets and durable request IDs. Final paired validation remains mandatory. A JSON fence cannot invoke Python execution.

Validation: **113 scoped tests passed**. New full-session tests exercise a schema-valid JSON request through guarded dispatch and final submission, check paired-unit charging, reject an ineligible case before backend execution, and verify old-contract rejection. All three saved rejected replies pass offline parsing under the new protocol; none was dispatched or reclassified as a completed audit. Four rendered prompt previews and source digests are recorded in `verification.json`.

The original/rich findings are unchanged: three format stops and one quota stop, no validated calibration final. The unfinished rich bias candidate remains preserved. Source code for the original attempt remains archived under `artifacts/research_v2/calibration_source_20261110_v1/`.

The latest available provider response says the subscription limit was reached and suggests trying again at7:24AM, without an unambiguous date/timezone or guarantee of available capacity. This saved response cannot establish current capacity. No paid route, model fallback, credit purchase or speculative quota probe was used.

Before another attempt: freeze a new setup/contract with the v2 parser flag, updated source/prompt hashes, explicit fresh attempt scope and output root; establish available subscription capacity. Do not point the old frozen contract at changed source, replay completed oracle work, or silently resume the historical failed sessions. The rendered files are previews, not an active run.
