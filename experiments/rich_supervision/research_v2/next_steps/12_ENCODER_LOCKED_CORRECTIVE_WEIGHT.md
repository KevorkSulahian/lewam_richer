# One encoder-locked corrective-weight comparison

Authorized by “do them all” on2026-11-02. This supersedes the unexecuted two-architecture proposal in07_CORRECTIVE_WEIGHT_CONTROL.md for the present scope; that earlier proposal remains historical. The spatial readout screen is complete and closed, not a pending control.

## Single changed factor

Use the simpler, fully source-encoder-locked architecture. Multiply the entire corrective native action/world/SIGReg objective by0.1 rather than1.0. Preserve source weights, encoder buffers/eval mode, downstream architecture, fit-only72ordinary episodes/113correction traces, crop, original normalization, seed7, per-update random seeds, optimizer/clipping,10passes and fixed update26600. Ordinary106400examples; corrective77910examples. No new data, spatial module, history adapter, larger model or new pretraining.

Reuse the exact completed encoder-locked ordinary43/48 and unit-weight rich41/48 controls after checkpoint/contract/source/case verification. Frozen43/48 is historical context. Do not rerun those fits/evaluations. New work is one coefficient0.1 fit and one48-case evaluation. A new versioned runner leaves original sources unchanged; coefficient1 reproduces the old native model, optimizer state and metric ledger exactly in a real-fit disposable check. Synthetic tests also verify ordinary invariance and the intended pre-clipping gradient mixture. Six disposable native updates are engineering work, not research initialization.

The7.6–10.8x earlier gradient ratio measures corrective action gradients on a small diagnostic sample. It does not calibrate the full native objective or prove gradient magnitude caused performance loss. Coefficient0.1 is one prospectively chosen hypothesis, not a tuned optimum.

## Bounds and stopping

[Contract](../CORRECTIVE_WEIGHT_CONTRACT.json): local only, paid cap$0; one fit up to2hours and one evaluation up to1hour,600seconds grace per invocation;50GiB free disk; progress warning after5minutes and stop after10minutes without committed progress. Best-effort GPU telemetry uses the tested WSL fallback and cannot abort work merely because telemetry is unavailable. Host sleep inhibition is unavailable; software watchdogs cannot run while the host is suspended or unscheduled. One persistent owned controller, immutable intents, no resume/retry or automatic extra seed. Any failed/incomplete fit blocks evaluation. Preserve failed/partial evidence.

## Fixed decision rule

Require coefficient0.1 >=41/48 and at least3net successes above BOTH locked ordinary43/48 and unit-weight rich41/48: at least46/48. Report both contrasts with paired episode-grouped intervals (24episodes, both flow seeds grouped,10000replicates,seed20261029). Preserve all outcomes. Repeated development use, source-pretraining exposure and one adaptation seed preclude confirmation claims.

A passing screen supports preparing a separate prospective confirmation design with independent adaptation seeds/new initializations, matched ordinary and unit-weight controls, a useful minimum effect and an explicit sample-size/resource calculation. Do not reuse this panel as confirmation or automatically launch it. A failed screen closes this coefficient/recipe without a sweep; next planning should examine correction content or missing teacher-state information before increasing capacity. An incomplete execution remains incomplete, not a negative result.

## Closeout

Audit all three endpoint identities, case ordering, new and preserved outcome/trace/video evidence, source encoder immutability and per-update coverage. Generate the report and append every result to the extended manuscript, preserving the original frozen paper and earlier failures. Update roadmap/AGENTS and commit/push the completed milestone. Automated PDF checks precede publication; final visual review remains explicit.
