# RSS mechanism corrected diagnostic v2

**Run:** `rss-mechanism-finish-20261026-v2`

**Status:** FAILED PREFLIGHT / STOPPED. The one-run authorization is consumed; the diagnostic is incomplete.

**Authorization:** After “Up to $5, one run, no retry” was proposed for the corrected mechanism diagnostic only, the user replied “go ahead” on 2026-10-26. No training, data collection, rollouts, or pilot was authorized. No further paid run is authorized by this record.

## Executed scope and outcome

- Submitted source commit `a4a12c8ed322aeb7bbfae9665cf59743ee3c314c`; call `fc-01M5W6NJG35VF3B4EN8YN889SK`; app `ap-O8blYyatsOKyCOOMFzEHdg`.
- One L40S, 8 CPU, 96 GiB, with a 3600-second execution limit plus 600-second startup. Requested-resource estimate was **$3.611664**, not an invoice; maximum authorized spend was **$5**.
- The corrected `evaluations` rollout root worked and the simulator environment was constructed. The command then failed after **39.398846503 seconds** because `development_000` was incorrectly looked up in the source demonstration HDF5, raising `KeyError`.
- These are fresh simulator initializations, not demonstration IDs. The local repair loads the saved `fresh-evaluation-v2` XML and NumPy initial state, verifies manifest/XML/state hashes, calls `runtime.reset(xml, state, seed=reset_seed)`, and then restores the rollout trace state. It now also requires exact post-reset/post-restore runtime states, validates outcome/trace linkage and hashes, and uses the shared sustained-divergence implementation.
- The exact app is stopped with zero owned active containers. Six files were downloaded and hash-verified; receipts are under `evidence/modal/rss-mechanism-finish-20261026-v2/` and raw artifacts under `artifacts/rss_mechanism_finish_v2/`.
- No preflight receipt, disagreement metrics, readout gate, gradients, or physical-stage results were produced. No optimizer updates, simulator actions, rollouts, confirmation/TEST selection, checkpoint promotion, pilot, or RLM change occurred.
- Local verification passes **219 tests with 8 skipped**, including a synthetic end-to-end reconstruction of all 180 cases. An independent audit of all 180 real traces and videos passed **2,160 integrity, transition, and outcome checks**. Native Torch/MuJoCo execution is unavailable locally, so the correction has not executed in the native diagnostic and the gate remains **UNMEASURED**.

## Completion criteria

A complete result would contain a passed native preflight, disagreement metrics, episode-held-out readouts and gate, eight matched gradient batches, saved-state physical stages, verified source/final model hashes, and zero-update/zero-action receipts. This run did not meet those criteria. It was stopped without retry as required; see `RSS_MECHANISM_REPORT.md` for the verified incomplete result.
