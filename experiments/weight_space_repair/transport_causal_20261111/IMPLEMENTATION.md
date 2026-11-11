> Terminal status: native screen complete; real compilation not qualified. See [results](RESULTS.md), [step 4 disposition](STEP4_STATUS.md) and `closeout.json`. No queued work.

# Implementation and execution status

User authorized steps 3 and 4 on 2026-11-11. Step 3 runs the previously proposed local scope: 120 episodes maximum, 48,000 actions, six hours, zero paid compute and zero LLM calls. The native runner uses an online past-only transport trigger and a separate source-hashed contract. Source traces must replay exactly; failed or ambiguous executions are not retried.

Step 4 has a working restricted compiler path: final-Euler target algebra, ridge/LP/bias two-row materialization, source/target/split/causal-receipt hashes, FIT membership checks, exposed/held-out rejection, saved-dtype edit bounds and exact preservation of other tensors/rows. The synthetic integration test actually writes and reloads a tiny test checkpoint. It is not a real-data repair.

Real fitting is conditional on the completed causal screen and qualified FIT targets. No discovery trajectory can become a fitting target. The native model integrator and action unnormalization were inspected to verify the target equation; whole-flow feature drift and action-chunk execution still require native evaluation after any real fit.

Runner: `PYTHONPATH=.:experiments/weight_space_repair MUJOCO_GL=egl ../artifacts/research_v2/native_runtime/bin/python experiments/weight_space_repair/transport_causal_20261111/run.py experiments/weight_space_repair/transport_causal_20261111/LOCAL_CONTRACT.json`. This command was launched once; do not repeat it. Check the exact output receipts first.

Raw output: `artifacts/research_v2/transport_causal_20261111_v1/`. Frozen source archive and run log: `artifacts/research_v2/transport_causal_20261111_v1_preparation/`. Both are outside Git.

The LP review is in [LP_REVIEW.md](LP_REVIEW.md). No external repository code was executed. There is no subscription or direct-API editor session in this scope.

The actual checkpoint uses 8 Euler steps, a 192-wide action-head input and 10 predicted action slots, with only 2 executed per replan. The transport trigger can begin between replans. Target construction therefore accepts an explicit boolean action-slot mask: for an odd trigger, the first buffered action can remain unchanged while the second is corrected. Unexecuted slots and earlier Euler steps need preservation targets; applying the correction to every predicted slot would not reproduce the causal intervention. Labels for future execution windows may require information absent at replan time, another reason to test pre-event observability and whole-flow behavior.
