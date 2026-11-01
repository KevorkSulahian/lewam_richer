# Bounded continuation after the spatial screen interruption

Status: user authorized this local continuation on 2026-11-02 with “do it”. Implementation and exact replay/native-load checks passed; scope is locked in [SPATIAL_RECOVERY_CONTRACT.json](../SPATIAL_RECOVERY_CONTRACT.json). The new explicit recovery authorization leaves the original no-retry contract and failure evidence unchanged. Check recovery execution/supervisor receipts for live state before any continuation. Paid cap is $0; no further retries. Sleep inhibition was denied by the host; watchdog limitations remain explicit.

## Inputs and immutable evidence

Use SPATIAL_RESIDUAL_CONTRACT.json and spatial_residual_partial_results/summary.json for exact source/cache identities, completed endpoint hashes and interrupted checkpoint SHA-256. Preserve spatial_residual_execution_v1 and all failure/supervisor receipts. Never rerun the two ordinary evaluations, any of the three complete fits, or the closed paired-correction program.

## Required engineering before launch

1. Create a separate versioned recovery entrypoint and output directory. Copy the verified spatial-rich checkpoint; verify its hash again after copying. Preserve its original training-spec identity; bind the recovery execution identity separately. Validate cursor 5,000, exact coverage, source encoder, optimizer and cache hashes before acquiring an exclusive fit lock. Reject a completed checkpoint, mismatched mode, duplicate launch or missing state.
2. Exercise split-versus-uninterrupted updates on a disposable small spatial model to verify model and optimizer replay, source immutability, deterministic schedule and per-update flow seeds. Then perform a no-update native strict load of the real saved checkpoint. Keep disposable engineering outputs separate from research endpoints. No intermediate policy scoring.
3. Add independent progress monitoring: checkpoint cursor/mtime heartbeat, GPU/process state, monotonic and wall-clock timestamps. Use a bounded owned process group and, if available, a suspend inhibitor. Investigate a stale checkpoint after five minutes; stop after ten minutes without committed progress. Record scheduler/suspend limitations: software timeouts cannot guarantee enforcement while the host is suspended or unscheduled.
4. Bind all new scripts and inputs in a committed recovery manifest before any continuation. Existing contract-bound training/evaluation sources remain unchanged. Test rejection of completed work and failure blocking dependent evaluations.

## Proposed maximum execution scope

- Local GPU only; paid spend cap **$0**.
- One spatial-rich resume invocation from saved cursor 5,000 through the original fixed cursor 26,600: exactly 21,600 additional committed updates. Keep the original seed, optimizer state, model, dataset, normalization, coefficient, batch sizes and ten-pass endpoint. At most 99 previously executed but unsaved updates may be replayed from the committed checkpoint; disclose this uncertainty.
- Fit limit: 2 hours active elapsed time plus 10 minutes setup/shutdown grace; also record wall time and stop on an observed wall-time excess. No second resume or restart.
- Only after a verified complete spatial-rich endpoint: evaluate saved pooled-rich and completed spatial-rich once each on the original 48 cases. Maximum 96 new cases, 1 hour per arm plus 10 minutes grace. Neither arm has any scored case to preserve. Use single-use per-case intents; partial evaluation failure stops the sequence, without automatic retries.
- At least 50 GiB free storage before each stage; one owned persistent supervisor, no duplicate launch. Preserve all failed/partial artifacts and verify actual process exit.

## Reporting and decision

Combine the preserved ordinary results with the new rich results only after checkpoint/case/trace/hash verification. Report all four scores, paired episode intervals, rich-minus-ordinary effects and their interaction. Rebuild the extended paper with every result and failure; preserve the frozen original.

The original screen requires spatial-rich >=41/48 and at least three net successes over BOTH spatial-ordinary and pooled-rich. With ordinary=45/48, that means spatial-rich=48/48 and pooled-rich<=45/48. A failure closes this readout without tuning thresholds, endpoints, capacity or correction weight. An incomplete continuation stays incomplete, not negative.

Only a completed passing screen supports a separate prospective confirmation design: independent adaptation seeds and new initializations, a matched pooled control, a minimum useful effect, episode-clustered power calculation and a concrete compute cap before scoring. No confirmation, larger model, alternative backbone or new collection is included here.

## Corrected startup authorization

V1 stopped before fit output: optional nvidia-smi monitoring was absent from the systemd PATH. No research update or evaluation occurred. The user explicitly authorized one corrected attempt. [V2 contract](../SPATIAL_RECOVERY_V2_CONTRACT.json) preserves the exact model/data/endpoint/evaluation scope and adds nonfatal telemetry with a WSL absolute fallback. V1 receipts remain in [startup failure evidence](../spatial_recovery_startup_failure/failure.json); V2 has separate execution/supervisor directories. No further retry is authorized.
