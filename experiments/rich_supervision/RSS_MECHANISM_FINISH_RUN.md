# RSS mechanism final diagnostic

**Run:** `rss-mechanism-finish-20261026-v1`

**Status:** FAILED PREFLIGHT/STOPPED. Loader correction and matched ordinary/corrective backward passed, then saved-state restoration failed on missing `development_frozen_p0_n8107001/outcome.json`. No complete preflight, readout gate, gradient result, physical-stage analysis, policy update, simulator action, rollout or pilot. Exact app `ap-yPEHqTQE6By0NfmlLgMCd5` stopped; six files read back. The no-retry authorization is consumed.

**Authorization:** After being asked to authorize “one diagnostic-only run with a maximum spend of $5, no retry, training, rollout, or pilot,” the user replied “ok do it” on 2026-10-26. This is a fresh scope and cap, not reuse of the exhausted completion authorization.

## Fixed scope

- Run the mandatory native deterministic-GPU preflight on saved TRAIN inputs: source load, centered visual encode, fixed-noise prediction, matched ordinary/corrective forward/backward, and one saved development state restoration. Execute no simulator action and no optimizer step.
- Only after preflight passes, complete the frozen disagreement, episode-held-out readout/gate, eight matched gradient batches, and saved-state physical-stage analyses in `scripts/rich/diagnose_rss_mechanism.py`.
- One L40S, 8 CPU, 96 GiB, 3600-second execution plus 600-second startup. Requested-resource estimate **$3.611664**, not an invoice. Maximum authorized spend **$5**. No retry, replacement worker, or automatic next stage.
- Use saved TRAIN corrections and saved development rollouts only. No new fit, policy optimizer update, simulator action, rollout, confirmation/TEST selection, checkpoint promotion, pilot, or RLM change, regardless of the gate outcome.
- Preserve every earlier failure. Stop only the exact new owned app; download and hash all artifacts; inspect figures; commit and push the report and receipts.

## Completion criteria

A complete result contains a passed native preflight, disagreement metrics, episode-held-out readouts and gate, eight matched gradient batches, saved-state physical stages, verified source/final model hashes, and zero-update/zero-action receipts. Any failure stops the run without retry and is reported as incomplete. Full rich-supervision tests and figure inspection are required before publication.
