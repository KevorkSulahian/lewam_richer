# RSS mechanism corrected diagnostic v2

**Run:** `rss-mechanism-finish-20261026-v2`

**Status:** AUTHORIZED/PREPARED. No cloud call yet.

**Authorization:** After “Up to $5, one run, no retry” was proposed for the corrected mechanism diagnostic only, the user replied “go ahead” on 2026-10-26. No training, data collection, rollouts, or pilot is authorized.

## Fixed scope

- Run the mandatory native deterministic-GPU preflight, then only if it passes complete disagreement, episode-held-out readout/gate, eight matched gradient batches, and saved-state physical-stage analyses.
- Use the corrected `evaluations` rollout root. All 373 saved development artifacts were verified read-only under `rss-mechanism-finish-20261026-v1/development_path_audit.json`.
- One L40S, 8 CPU, 96 GiB, 3600-second execution plus 600-second startup. Requested-resource estimate **$3.611664**, not an invoice. Maximum authorized spend **$5**. No retry, replacement worker, or automatic next stage.
- Saved TRAIN corrections and saved development rollouts only. No new fit, optimizer update, simulator action, rollout, confirmation/TEST selection, checkpoint promotion, pilot, or RLM change under either gate outcome.
- Preserve every earlier failure. Stop only the exact new owned app; download and hash all artifacts; inspect figures; commit and push the report and receipts.

## Completion criteria

A complete result contains a passed native preflight, disagreement metrics, episode-held-out readouts and gate, eight matched gradient batches, saved-state physical stages, verified source/final model hashes, and zero-update/zero-action receipts. Any failure stops without retry and is reported as incomplete. Full rich-supervision tests and figure inspection are required before publication.
