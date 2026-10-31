# One prospective control: lock the source visual representation

Status: specified after the saved-data audit; not implemented as a training runner or launched. No paid scope. This replaces automatic progression to the weight 0.1 proposal, without modifying its historical specification.

## Question

Does preserving the complete source image encoder during continuation prevent loss of ordinary competence and allow corrective data to help? This tests an adaptation restriction. It does not test a new encoder, increased capacity, preference learning or a proven cause of forgetting.

Prior RSS freezes running statistics and adds output preservation. The new restriction additionally freezes every encoder parameter, including keypoint/readout/projector parameters, and every encoder buffer. Existing `configure_trainability(..., 'frozen')` is insufficient: it re-enables projector/readout/keypoint parameters. Do not silently reuse that helper as a full lock.

## Exact intended comparison

- Original LeWAM architecture only; no executed-history adapter. Same frozen source checkpoint, action normalization, seed 7, camera/history layout and native losses as the original pilot.
- Two NEW arms: full-encoder-lock ordinary; full-encoder-lock ordinary+rich. Both freeze the entire visual encoder, execute it in evaluation mode, exclude its parameters from AdamW and preserve every encoder state-dict byte. The remaining transformer and heads follow the original trainability and optimizer recipe. The single changed treatment is the full encoder lock, including its forward-mode semantics.
- Fit corpus unchanged: 72 ordinary episodes, 113 correction traces from 68 of those episodes; no post-success filtering, new weights, stage balancing or rejected-action invention. Ten passes, 26,600 updates, 106,400 ordinary examples; rich additionally 77,910 corrective examples. Corrective coefficient stays 1. Final pass-10 endpoint only.
- Existing full-adaptation original ordinary 34/48, rich 16/48 and frozen 43/48 are historical comparisons, not new matched controls. The two new arms provide the within-restriction ordinary/rich comparison. Reuse the original 48-case development panel only for the declared screen; disclose repeated use. No history-arm expansion.

## Required preparation before execution

Implement a separate versioned runner without modifying contract-bound completed sources. Verify strict checkpoint loading, identical initial evaluation outputs, complete encoder parameter/buffer immutability across actual optimizer updates, nonzero intended downstream gradients, exclusion from optimizer groups, and behavior after parent `.train()` calls and checkpoint reload. Preserve world/action target routing, flow seeds, data order and masks. A synthetic pass alone cannot establish native runtime readiness.

Freeze a machine-readable contract with all source/config/data hashes and measured native resource requirements. Prospective execution ceiling: two local fits (2 hours each), two 48-case local evaluations (1 hour each), 10 minutes shutdown grace per call, 50 GiB free space, no retries or endpoint sweeps, zero paid spend. These are ceilings, not measured runtime estimates. Use the existing persistent supervisor and exact owned-process shutdown/readback pattern. A failed preparation or execution gate stops dependent work; preserve partial artifacts. This document is a specification, not an execution receipt.

## Decision rules

Report rich minus matched locked ordinary, both versus frozen, and both versus the historical full-adaptation arms. Retain every outcome and episode-grouped paired intervals. The development screen requires rich to exceed locked ordinary by at least 5 percentage points (at least three of 48 cases net) AND reach at least 41/48, the proposed source-retention guardrail. These are screening thresholds, not significance or generalization claims.

If locked ordinary fails to retain source competence, full encoder drift alone is insufficient to explain the continuation problem. If ordinary retains competence but rich does not, this restriction does not make the current corrections useful. If both criteria pass, specify fresh initializations and independent adaptation seeds before confirmation; do not select among further frozen subsets, loss weights or endpoints using this panel. A failed screen closes this variant.

Spatial-token encoders remain a separate subsequent hypothesis, requiring their own source/alignment controls. Teacher-memory logging and paired student/teacher proposals require a collection design; they cannot be retrofitted into the current archives as observed evidence.
