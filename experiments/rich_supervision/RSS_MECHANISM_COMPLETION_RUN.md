# RSS mechanism diagnostic completion

**Run:** `rss-mechanism-completion-20261026-v1`

**Status:** FAILED PREFLIGHT/STOPPED. Visual encode and fixed-noise prediction passed; native loader pair unpacking failed before matched backward or full extraction. No retry, gate, pilot, policy update, simulator action or rollout. Exact app stopped and six files read back.

**Authorization:** User selected “Preflight + finish audit” after the incomplete `rss-mechanism-20261025-v1` report. Separate maximum **$5**; no pilot or additional fit/evaluation budget.

## Fixed scope

- First run a tiny native deterministic-GPU preflight on saved TRAIN inputs: source load, centered visual encode, fixed-noise action prediction, one matched ordinary/corrective action-flow forward/backward, and one saved development state restoration. Execute no simulator action and no optimizer step.
- Only if that preflight passes, complete the existing frozen corrective observability/readout, matched-gradient, and saved development physical-stage analyses in `scripts/rich/diagnose_rss_mechanism.py`.
- One L40S, 8 CPU, 96 GiB, 3600-second execution plus 600-second startup. Requested-resource estimate **$3.611664**, not an invoice. No retry or replacement worker.
- Use saved TRAIN corrections and saved development rollouts only. No confirmation/TEST selection, new rollout, new policy fit, optimizer update, checkpoint, promotion, automatic next stage, or RLM change.
- The episode-held-out readout gate is reported as a measurement only. **Neither gate outcome authorizes a pilot in this scope.** The earlier $10 conditional-pilot allowance is not carried into this authorization.
- Preserve all earlier failures. This is a fresh explicitly authorized diagnostic completion, not a claim that the earlier final-repair limit was relaxed.
- Stop only the exact owned app; download and hash all artifacts; commit and push the report and receipts.

## Completion criteria

A complete result contains a passed native preflight, disagreement metrics, episode-held-out readouts and gate, eight matched gradient batches, saved-state physical stages, verified source/final model hashes, and zero-update/zero-action receipts. Any failure stops the run without retry and is reported as incomplete. Full rich-supervision tests and figure inspection are required before publication.
