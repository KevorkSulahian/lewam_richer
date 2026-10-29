# Executed-action history: first implementation milestone

29 October 2026. **Preparation in progress; no pilot launched.** This milestone
implements the reusable input path and tests it with the native model on synthetic
tensors. It does not complete the full matched-pilot preparation contract.

## Implemented

- `executed_action_history.py`: independent per-environment histories; explicit
  reset; consecutive execution acknowledgments; source-statistic normalization;
  previous command aligned to each strided observation; separate validity mask;
  bounded retained history. Predicted chunks, duplicate steps and future requests
  are rejected. The caller must record the actual command after acceptance,
  including any clipping applied upstream. The module does not infer execution.
- A recorded-episode reference producer reads only the prefix preceding an
  observation. This intentionally simple producer is for alignment verification;
  a production loader should gather the same indices directly rather than replay
  the prefix for every sample.
- `ActionHistoryLeWAM`: explicit `executed_history=(actions, valid)` input for
  prediction and training, with a zero-initialized linear residual into each
  visual history token. Inputs are previous normalized actions plus availability;
  unavailable/padded tokens contribute zero. Future visual targets remain native.
  The native action target, flow head and loss weights are unchanged.
- A shared history-conditioning hook keeps ordinary ResearchLeWAM behavior and
  state-dict keys unchanged. The new adapter has a separate checkpoint version
  and action-dimension guard and rejects implicit legacy checkpoint conversion.
  Initializing from the source requires explicit strict loading into `.native`.

No simulator evaluator has been switched to this adapter. Returning an action
from the existing policy is not proof it was executed; acknowledgment belongs
at the environment-step boundary. That integration remains required.

## Verification

| Check | Result | Scope |
|---|---|---|
| Lightweight rich-supervision suite | 266 passed, 10 skipped | Local Python 3.12 |
| Research model and executed-history tests | 15 passed | Pinned native Python/Torch runtime, CPU synthetic tensors |
| Source prediction and objective parity | Exact | Same miniature native weights, inputs and flow randomness |
| Adapter gradient | Nonzero | Backward only; no optimizer update |
| Masking, temporal isolation, checkpoint reload | Passed | Synthetic model inputs |
| Reset, independent environments, stride, future suffix exclusion | Passed | Command tracker and reference producer |
| Frozen-paper/program audit | Passed | Existing source/evidence integrity |

An initial tracker test compared float32 normalization against float64 arithmetic
with bitwise equality. It failed at a 2.98e-9 discrepancy. The independent formula
check now uses relative tolerance 1e-7; same-path training/online comparisons
remain exact. This was a test precision correction, not a scientific run retry.

Audit receipt: workspace-local
`artifacts/research_v2/action_history_preparation_v1/frozen_audit.json`.
No policy updates, scored rollouts, simulator commands or cloud jobs occurred.
No new task-success result or resource estimate follows from these checks.

## Proposed comparison and next work

| Arm | Inputs | Training source |
|---|---|---|
| Frozen reference | Original images | Unchanged checkpoint |
| Original ordinary | Original images | Ordinary demonstrations |
| Original rich | Original images | Ordinary plus corrective demonstrations |
| History ordinary | Images plus executed-action history | Ordinary demonstrations |
| History rich | Images plus executed-action history | Ordinary plus corrective demonstrations |

The primary richer-data contrast is rich versus ordinary **within each input
architecture**. History rich versus original ordinary alone cannot identify the
effect of richer data. No residual-action target, extra geometry loss, encoder
swap or gradient balancing is introduced in this first comparison.

Next, in order:

1. Wire indexed history gathering into the real ordinary/corrective loader.
   Verify saved episode/action units, image timing, takeover boundaries and reset
   masks against the reference producer. Preserve the original-policy prefix
   before teacher takeover. Exclude development/audit episodes from pilot fitting.
2. Connect execution acknowledgments to a dedicated evaluator adapter. Check
   replanning after partial chunks, individual environment resets, clipping,
   actual executed commands and deterministic checkpoint reload with the source
   checkpoint and real TRAIN windows. Synthetic tests here do not satisfy that gate.
3. Freeze the source manifest and sampling contract: declare whether to use all
   available fit-partition successes or only the joint-success subset, exact
   counts, equal ordinary exposure, objective normalization, optimizer, complete
   passes, endpoint and history-corruption policy. The global 190 successes
   include development/audit partitions and are not all eligible for fitting.
4. Profile bounded local forward/backward batches without optimizer updates;
   record memory, throughput and extrapolation limits. Then publish the exact
   training budget, recovery rules and prospective development evaluation manifest.
5. Execute the matched pilot only after its concrete execution scope is settled.
   Paid execution additionally needs a fresh explicit scope and spend cap.

Full specification: [matched pilot preparation](next_steps/03_MATCHED_PILOT_PREPARATION.md).
Separate public-facing draft: [teaching a robot to recover](../../../docs/blog_drafts/01_teaching_a_robot_to_recover.md).
