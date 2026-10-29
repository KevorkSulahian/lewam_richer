# Executed-action history: native integration and local profile

29 October 2026. **Saved-TRAIN integration passed; no policy training or scored
rollout.** This advances the [preparation plan](next_steps/03_MATCHED_PILOT_PREPARATION.md).
The frozen negative paper and all historical experimental scores are unchanged.

## What now works

The new `ActionHistoryDataset` wraps the native `TrajectoryDataset`, leaving its
eight-item image/target tuple unchanged. It gathers u[t−1] at every history
observation directly, uses source normalization in float32, and respects episode
boundaries. Corrective traces retain their original-policy prefix; teacher takeover
does not reset action history. This is an opt-in loader wrapper, not a change to
legacy training commands or their half-precision action targets.

`ActionHistoryPolicy` extends the actual native policy's frame cache and action
buffer. It conditions latents at replanning and requires acknowledgment of each
applied command before another prediction. `step_and_acknowledge` acknowledges
only after a successful callback return. Callers provide post-clipping commands;
the callback must not silently modify them. Environment resets clear histories,
cached frames and unused predicted actions independently for each environment.

```mermaid
flowchart LR
    O[Current observation] --> P[Predict action chunk]
    P --> Q[Take next command]
    Q --> C[Apply clipping]
    C --> E[Environment step]
    E --> A[Acknowledge applied command]
    A --> H[Update executed history]
    H --> O
```

If stepping fails, acknowledgment does not happen and prediction remains blocked
until explicit recovery/reset. The general simulator launcher has **not** been
switched to this policy. A dedicated pilot runner must call this boundary and
signal auto-resets correctly. Callback tests and recorded-prefix replay are not
proof of closed-loop simulator integration.

## Measured checks

| Check | Result |
|---|---|
| Ordinary/corrective source | Four windows from two fit episodes; one joint-success and one progress-only corrective case |
| Dataset/checkpoint/config/trace identity | Hash verified |
| Indexed versus sequential-reference history | Exact |
| Native image/target tuple | Exact, unchanged |
| Recorded-prefix policy versus training-side predictions | Exact |
| New adapter gradient | Nonzero on real-input native backward |
| Model parameters and buffers | Identical hashes before/after |
| Lightweight suite | 266 passed, 11 skipped; additional skip is the new Torch integration module |
| Native targeted suite | 17 passed; final two integration tests also passed after removing a preprocessing stub |
| Frozen-paper/program audit | Passed |

Saved ordinary states were restored and rendered, and corrective images came from
saved traces. No simulator action was executed. This checks alignment at the
selected real windows; it does not revalidate every frame in the dataset. Reset,
stride, partial-chunk, clipping, failed-step and multi-environment cases are
covered by synthetic integration tests. Future input suffixes cannot influence
the reference producer. The native data test also checks nonzero global episode
offsets, preventing previous-episode leakage.

The original diagnostic runtime lacked `stable-worldmodel`. We installed the
repository's pinned 0.1.1 with its format/train extras, constraining all existing
runtime versions. Seven additive packages are recorded in
[requirements-action-history-policy.txt](requirements-action-history-policy.txt).
An initial import check failed on missing `lancedb`; installing the declared
extras resolved it. No native scientific run failed or was repeated.

## Eligible source inventory

| Fit source | Episodes | Traces | Eligible action starts |
|---|---:|---:|---:|
| Ordinary demonstrations | 72 | 72 | 10,640 |
| Successful progress-preserving corrections | 68 | 113 | 7,791 |

The 113 corrective traces comprise 76 joint-success and 37 progress-only cases.
The first eligible corrective action is at takeover; the preceding command can
belong to the original policy. The last saved post-action state is a target, not
an extra command. Short terminal chunks retain native validity masks.

**Proposed pilot source choice: all 113 fit-partition successful corrections.**
This deliberately tests broader coverage than the original matched 131-case
study; it is not a replay of that historical experiment. No development or audit
trace is included in this fitting inventory. Counts and trace hashes are in the
[inventory](action_history_native_evidence/inventory.json). The manifest still
needs the deterministic training schedule before it is a launch contract.

## Bounded local resource measurement

RTX 4090 Laptop GPU; four real windows per batch, eval-mode full native objective
and backward, no optimizer. Four repetitions, first treated as warmup:

| Measurement | Observed |
|---|---:|
| Warmup forward/backward | 193.3 ms |
| Subsequent repetitions | 45.4, 46.6, 46.3 ms |
| Median after warmup | 46.3 ms |
| Peak Torch allocated GPU memory | 430,057,472 bytes (410.1 MiB) |

This is a small in-memory engineering measurement. It excludes optimizer state,
train-mode behavior, augmentations, image preparation, checkpoint I/O and rollout
cost. It cannot establish full-training capacity, a paid invoice or an execution
cap. The four repetitions are not scientific replicates and did not update weights.

## Next implementation milestone

1. Build the deterministic four-arm runner: original/history inputs crossed with
   ordinary/rich data, plus the unchanged reference. Fix all 113 fit corrections,
   complete-pass counts, batch composition and equal ordinary exposure before
   fitting. Keep original native action targets; no extra encoder or loss factor.
2. Test sampler coverage, checkpoint/optimizer recovery and fixed endpoints using
   synthetic inputs. Measure the exact proposed train-mode microbatch path with
   no parameter updates; include optimizer-memory estimates and image preparation.
   The current profile is insufficient for a total-duration commitment.
3. Connect the dedicated runner's simulator step to the acknowledgment adapter;
   perform a bounded, unscored engineering reset/chunk check under a concrete local
   scope. Then lock development starts/noise, execution prefixes, failure rules,
   elapsed-time/storage limits and source hashes in the pilot contract.
4. Run policy fits and evaluations only after that contract is concrete. Paid
   compute still requires fresh explicit scope and cap. No pilot is queued here.

Evidence: [results](action_history_native_evidence/results.json),
[run/source contract](action_history_native_evidence/contract.json),
[readback validation](action_history_native_evidence/validation.json).
Full local artifacts: `artifacts/research_v2/action_history_native_v1/` outside Git.
