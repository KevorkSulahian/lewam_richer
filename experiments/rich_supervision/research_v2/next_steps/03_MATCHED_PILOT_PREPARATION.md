# Next item: prepare one matched policy pilot

Latest status (29 October): preparation is complete; see the
[readiness report](../HISTORY_PILOT_READINESS_REPORT.md) and
[fixed local contract](../HISTORY_PILOT_CONTRACT.json). Earlier progress notes below
are historical. Native policy fits and scored rollouts remain unexecuted; paid
execution is not authorized.

Status: preparation only. No policy fit, rollout, compute purchase or paid
authorization follows from this document. The completed negative paper stays frozen.

29 October implementation update: the causal command tracker, reference producer
and versioned zero-initialized model adapter are implemented and tested. Native
synthetic prediction/loss parity, gradients and reload pass. Real loader/evaluator
wiring and resource/evaluation contracts remain pending; see the
[implementation report](../ACTION_HISTORY_PREPARATION_REPORT.md).

Further 29 October update: indexed native loader and acknowledgment-policy
adapter now pass saved-TRAIN alignment and a small no-update backward profile.
See [native integration report](../ACTION_HISTORY_NATIVE_REPORT.md). Four-arm
runner, exact sampling/recovery/evaluation contract and full resource estimate
remain pending; closed-loop integration has not been exercised.

## Candidate and decision boundary

The measured diagnostics favor testing whether the existing visual representation
can use **previous executed actions** effectively. They do not establish that a
larger architecture is needed. History robustness is mixed; measured corrective
gradients are larger but not strongly, consistently opposed to ordinary gradients.

Use action-history access as the first architectural factor. Keep the original
action target and flow head unchanged initially. Residual action targets are a
separate later ablation, so their effect is not confounded with input access.
This is a candidate design, not an efficacy claim or a chosen final method.

## Preparation steps

1. **Lock the question and comparison.** Specify original versus history-conditioned
   LeWAM, each with ordinary-only versus ordinary-plus-corrective training, plus
   the unchanged frozen reference. The core contrast is rich versus ordinary
   within the same architecture and deployment inputs. Architecture-only gains
   do not establish richer-supervision benefit.
2. **Implement causal action history.** At observation t, provide only actions
   already executed through t−1. Match reset/missing-history handling, action units,
   clipping and action-chunk execution prefixes between training and inference.
   Distinguish recorded teacher actions during fitting from learner-executed
   history during evaluation. Use a versioned adapter with a zero-initialized
   path and exact source-output parity; preserve legacy checkpoints.
3. **Verify the proposed path without policy training.** Check source parity,
   nonzero new-input gradients, masking, reset, multiple environments, chunk
   boundaries, actual executed versus merely predicted actions, and deterministic
   checkpoint reload. Run the native miniature path locally. No synthetic check
   substitutes for native action-history alignment.
4. **Freeze the training/data contract.** Use TRAIN corrections strictly after
   takeover, preserve source episode partitions, and declare treatment of all190
   successes versus the original131 before fitting. Equalize update budgets and
   ordinary-data exposure across controls. Record the same masking, sampling,
   augmentation, optimizer and endpoints. Decide and disclose history corruption
   before fitting; do not tune it against old audit outcomes.
5. **Instrument without adding another experimental factor.** Record ordinary and
   corrective loss/gradient scales, source retention, clipping and per-source
   exposure in every arm. Keep the ordinary/rich objective definition explicit.
   Do not quietly add gradient surgery, norm balancing, geometry supervision or
   a new encoder to only the favorable arm. Historical balanced-RSS results must
   remain visible; do not repeat completed fits as new work.
6. **Measure resource needs.** Profile only an explicitly bounded engineering path,
   then specify batch size, memory, complete data passes, elapsed-time limits,
   storage, checkpoint recovery and stopping rules. Local capacity is not a promise
   that full training will fit. Any paid run requires a fresh concrete scope and cap.
7. **Prepare prospective evaluation.** Use development-only screening with shared
   starts/noise and matched action-history execution. Fix endpoints and failure
   handling before outcomes. Existing audit scores cannot select this pilot. A
   promising pilot still needs fresh locked evaluation, independent training seeds
   and eventual Tool Hang replication.
8. **Publish the reviewable contract.** Commit native wiring, tests, exact arm/config
   matrix, source/checkpoint hashes, training counts, runtime estimate and evaluation
   manifest. Mark any unmeasured resource or implementation field as pending.
   Do not launch training until the concrete execution scope is settled.

## Completion criterion

A working, tested action-history path and a fully specified, costed comparison
that a reviewer can assess. Preparing the contract is distinct from executing or
passing the pilot. If the native path fails, preserve the evidence and repair it
locally before committing to a training run.

Evidence: [component gradients](../COMPONENT_GRADIENT_REPORT.md),
[history robustness](../ACTION_HISTORY_ROBUSTNESS_REPORT.md),
[corrected labels](../CORRECTED_LABEL_EVIDENCE_REPORT.md), and
[transition/source audit](../ACTION_TRANSITION_REPORT.md).
