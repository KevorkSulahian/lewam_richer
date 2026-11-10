## Submission: unchanged weights

I withdrew the attempted repair. **Current patch: 0 changed parameters; L2 and maximum absolute delta both 0.**

### Hypothesis and intervention
`action_out.1.bias[0]`, the x-translation flow-output bias, was **1.072414**, while the other output biases ranged from −0.0653 to 0.0384. This was a plausible source of persistent positive-x drift, but its magnitude alone did not establish corruption.

I tested one fixed intervention: set that scalar to zero, leaving every other parameter untouched. The candidate changed one parameter, with L2/max delta 1.072414.

### Paired native practice outcomes

| Case | Original audited policy | Zero-bias candidate | Change |
|---|---|---|---|
| `episode_000` | Failure: no sustained grasp, 400 steps | **Success**, 182 steps | Repair |
| `episode_001` | **Success**, 146 steps | Failure: raised near peg but unfinished, 400 steps | Regression |
| `episode_002` | Failure: no sustained grasp, 400 steps | Failure: grasped and raised, but unfinished, 400 steps | No native-success repair |

Both policies succeeded on **1/3 cases**. The candidate improved grasping on two cases but lost an existing task success. That does not justify retaining it; I reverted rather than tune further against exposed cases.

### Final current-weight validation
After rollback, I queried **both policies** on `snapshot_000` and `snapshot_003`. Shared pixels, noise, and predicted action chunks matched exactly; maximum action difference was **0** on both cases.

These are rollback/prediction checks, **not additional native rollout confirmations**.

**Service usage:** 8 rollout policy-units—2 original-only evaluations plus 3 paired cases—and 4 snapshot policy-units for final paired validation.

### Conclusion
The tested scalar materially affects behavior, but the evidence does not establish that zeroing it is a beneficial repair or that an introduced defect exists. These are selected, exposed-practice results, not a generalization estimate. No sealed confirmation or clean-reference comparison was performed.