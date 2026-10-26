# RSS mechanism corrected diagnostic v3

**Run:** `rss-mechanism-finish-20261026-v3`

**Status:** PREPARED — AWAITING A NEW NUMERIC SPENDING CAP. No cloud call has been submitted.

**Authorization boundary:** The user's “ok lets do it” approved proceeding with the native diagnostic plan, but did not specify a new spending cap. The earlier $5 one-run authorization was consumed by v2 and cannot be reused. `RSS_MECHANISM_FINISH_V3_APPROVAL.json` deliberately blocks submission until explicit budget approval is recorded.

## Fixed scope

- Submit exactly one corrected diagnostic from the current verified source, then stop without retry on either success or failure.
- Run the mandatory native deterministic-GPU preflight, then only if it passes complete disagreement, episode-held-out readout/gate, eight matched gradient batches, and saved-state physical-stage analyses.
- Use the corrected `evaluations` rollout root and `fresh-evaluation-v2` XML/state/seed initialization records. Require manifest, XML, state, outcome, and trace hash checks plus exact runtime reset/restore states.
- One L40S, 8 CPU, 96 GiB, 3600-second execution plus 600-second startup. Requested-resource estimate **$3.611664**, not an invoice. The user-approved cap must be at least this estimate.
- Saved TRAIN corrections and saved development rollouts only. No new fit, optimizer update, simulator action, rollout, confirmation/TEST selection, checkpoint promotion, pilot, automatic next stage, or RLM change under either gate outcome.
- Commit and push the exact source before launch. Preserve all artifacts and failures, stop only the exact owned app, download and hash all outputs, and publish the verified result.

## Completion criteria

A complete result contains a passed native preflight, disagreement metrics, episode-held-out readouts and gate, eight matched gradient batches, saved-state physical stages, verified source/final model hashes, and zero-update/zero-action receipts. Any failure stops without retry and is reported as incomplete. Local tests and synthetic reconstruction do not substitute for native execution.
