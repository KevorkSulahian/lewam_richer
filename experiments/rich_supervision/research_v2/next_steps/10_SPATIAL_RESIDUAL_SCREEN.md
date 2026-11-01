# One spatial-information experiment

Current status: interrupted during spatial-rich fitting; ordinary controls both45/48, pooled-rich fit complete. See [partial report](../SPATIAL_RESIDUAL_PARTIAL_REPORT.md) and [continuation specification](11_SPATIAL_INTERRUPTION_CONTINUATION.md). The design below is the original fixed specification. The paired-controller variant stays closed. The 5,208 counterfactual pairs are not used for this experiment.

## Choice and isolation

Use the unchanged frozen source ResNet/keypoint/projector and original downstream model. Add one residual readout with four 2x2 pooled trunk-cell tokens, a source-latent query, 64-dimensional keys/values, positional coordinates and a zero-initialized output projection. The native policy still receives one192-dimensional latent per view/history step: this is a spatial-token READOUT, not extra native transformer tokens or a different backbone.

The pooled control averages those same four cells and repeats that vector into four slots. It has the same90,624 additional parameters, initial parameter bytes, query/coordinate machinery and native token layout. Its repeated values remove within-grid information; equal parameter count does not imply equal effective functional capacity. The frozen original latent is retained in both modes. Both start with exact native source predictions and losses, avoiding a randomly replaced encoder. Train residual readout and downstream model; keep all source encoder parameters/buffers immutable. No DINO, bigger transformer, new sensor, collection or preference loss is included.

Native preflight used three disposable ordinary-data updates per mode, with exact initial prediction/loss parity, source immutability, optimizer exclusion and checkpoint reload. This is engineering evidence only. Observed warm ordinary updates were0.040–0.056seconds; full run duration is unmeasured. Preserve preflight receipts and source hashes.

## Staged four-arm design and bounds

Stage1: fit pooled-ordinary and spatial-ordinary; then evaluate each on the fixed48-case development panel. Require each ordinary arm to reach41/48 before spending on the corresponding rich comparison; if either fails, stop BOTH rich fits and report the incomplete factorial explicitly. This tests retention before expanding supervision. No reruns or alternative checkpoints.

Stage2, only if both ordinary controls pass: fit pooled-rich and spatial-rich and evaluate their fixed endpoints. All four arms use source initialization, seed7, the old fit-only72 ordinary episodes and113 successful correction traces, ten passes,26,600 updates and106,400 ordinary examples. Rich arms add77,910 corrective examples. Use the same native action/world/SIGReg objective, corrective weight1, batch size4 per source, AdamW1e-5, weight decay1e-4 and clipping1 as the previous locked experiment. Existing frozen43/48 and locked ordinary43/48/rich41/48 are contextual references, not replacements for the new matched controls.

Maximum local scope: four fits at2h each, four48-case evaluations at1h each,10minutes startup/shutdown grace per call,50GiB free disk, zero paid spend, no retries. With a failed ordinary gate the rich stages remain unexecuted. Use persistent supervision and single-use output directories; retain partial/failed work. Hash-bind source/config/cache and every endpoint. No confirmation or extra seed is included in this execution ceiling.

## Screening and interpretation

Report every completed arm, paired episode-grouped intervals, rich-minus-ordinary within each mode, spatial-minus-pooled within each supervision condition, and the difference of those two richer-data effects. The screen requires spatial-rich at least41/48, at least3/48 net more successes than spatial-ordinary AND at least3/48 more than pooled-rich. These are fixed descriptive development thresholds, not significance claims. Repeated panel use and source-pretraining exposure remain explicit.

If ordinary retention fails, stop this variant; do not infer that spatial information is useless. If the full screen fails, close this tested readout without a coefficient/size/endpoint sweep. No larger architecture is automatically queued.

## Conditional expansion

Only a useful screen permits a separately frozen confirmation design. Specify new initializations, independent adaptation seeds, case clustering, minimum effect and sample size from prospective development variance before scoring. Do not use the original RSS confirmation or sealed correction audit to choose endpoints. Confirmation budgets and exact counts must be concrete before execution. Tool Hang or increased model capacity comes only after independently supported benefit, with separate matched controls. A passed preparation check alone authorizes none of these efficacy claims.
