# RSS mechanism corrected diagnostic v3

**Run:** `rss-mechanism-finish-20261026-v3`

**Status:** FAILED PRE-INVOCATION / STOPPED. The single-use run scope is consumed; no retry is authorized.

**Authorization:** After “Approve a $5 cap for one v3 diagnostic run, no retry” was requested, the user replied “yea go ahead” on 2026-10-26. This authorized one corrected diagnostic under a **$5 maximum**, with no training, data collection, simulator actions, rollouts, or pilot.

## Observed outcome

- Submitted source: `b5b19cfb5d43a888591196c7b429e6421a0a390b`; call `fc-01M5WHC2B1T895W676VZWAKTW8`; app `ap-S5hpCiWSyYhN19FJ4ftaVO`.
- The submission used `modal run modal_rss_mechanism_finish_v3.py` without `--detach`. Modal reported `Stopping app - local entrypoint completed.` and `Runner terminated.` The call returned a blank `RemoteError` before writing `invocation.json`, `protected_source.json`, `diagnostic/started.json`, or `preflight.json`.
- No native diagnostic command, model computation, optimizer update, simulator action, rollout, or pilot occurred. The readout gate and gradient hypothesis remain **UNMEASURED**.
- Verified readback contains `files: []`, `APP_STATE_STOPPED`, and zero owned active containers. Only the exact owned app was stopped. Actual spend is unknown; no invoice is inferred.
- The preceding direct local import of the entrypoint created no Modal call or receipt and was not a second submission. The failed reader was repaired locally to accept a missing remote output prefix; its verified empty readback is preserved under `evidence/modal/rss-mechanism-finish-20261026-v3/`.

## Local submission hardening

The entrypoint now calls `require_detached_modal_run(sys.argv[1:])` before approval validation or function submission. Direct tests cover canonical `modal run --detach` / `modal run -d` acceptance and rejection of missing, non-detached, and misplaced-flag invocations. The original approval is marked `consumed` with its call ID, so the existing `validate_approval` check rejects any reuse. These are local safety checks; they do not execute or complete the native diagnostic.

Any future diagnostic requires newly versioned source, contract, approval, and output namespace, plus new explicit scope and spend-cap authorization. It must use detached submission (`modal run --detach <new-entrypoint>`). The consumed v3 entrypoint is intentionally locked against reuse.

## Original fixed scope

- One L40S, 8 CPU, 96 GiB, 3600-second execution plus 600-second startup. Requested-resource estimate **$3.611664**, not an invoice.
- Mandatory native deterministic-GPU preflight before disagreement, episode-held-out readout/gate, eight matched gradient batches, and saved-state physical-stage analyses.
- Corrected `evaluations` rollout root and `fresh-evaluation-v2` XML/state/seed initialization records, with manifest, XML, state, outcome, and trace hash checks plus exact runtime reset/restore states.
- Saved TRAIN corrections and saved development rollouts only. No new fit, optimizer update, simulator action, rollout, confirmation/TEST selection, checkpoint promotion, pilot, automatic next stage, or RLM change under either gate outcome.

## Completion criteria

A complete result contains a passed native preflight, disagreement metrics, episode-held-out readouts and gate, eight matched gradient batches, saved-state physical stages, verified source/final model hashes, and zero-update/zero-action receipts. This attempt produced none of those scientific artifacts. Local tests and synthetic reconstruction do not substitute for native execution.
