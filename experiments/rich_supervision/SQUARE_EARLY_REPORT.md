# Square: stopping before late offline overfitting

All120 declared new pass30 validation recordings completed;120 pass120 reference recordings are reused. No training or TEST rerun occurred.

**Finding:** Stopping at pass30 reduced task completion in all four matched comparisons. The lower offline validation action loss did not identify the better controller. This refines the original diagnosis: late offline-loss overfitting is visible, but it does not establish that task-completion performance deteriorated. Pass120 controls the task better than pass30 here; retain it as the reference. Future checkpoint selection should include declared validation task rollouts, with an independent final evaluation reserved for confirmation.

![Task completion](figures/square_early_success.png)

| Arm/noise | Pass30, new | Pass120, reused | Gained | Lost | Net |
|---|---:|---:|---:|---:|---:|
| location_validation_170007 | 12/30 | 23/30 | 2 | 13 | -11 |
| location_validation_70007 | 12/30 | 21/30 | 2 | 11 | -9 |
| vanilla_validation_170007 | 17/30 | 24/30 | 4 | 11 | -7 |
| vanilla_validation_70007 | 14/30 | 24/30 | 3 | 13 | -10 |

| Offline validation action loss, lower is better | Pass30 | Pass120 |
|---|---:|---:|
| vanilla | 0.753 | 1.032 |
| location | 0.743 | 1.037 |

The audit strictly reloaded both retained pass30 models and reproduced all4,390 native validation decision points to1e-5 tolerance. Both weights already received30 complete TRAIN passes /8,070 updates; no optimizer ran in this continuation. Pass30 is the earliest retained snapshot; exact pass21/28 minimum checkpoints are unavailable. Those lower offline losses alone do not prove better closed-loop control; the table reports the actual task result.

[Watch all matched validation inference](http://127.0.0.1:4189/)

![First fixed validation case](figures/square_early_first_validation.gif)

This is retrospective validation tuning on the same30 starts at two noise seeds, not60 independent demonstrations or two training replicas. Both endpoints belong to the same original training trajectories. The already-opened Square TEST is not rerun or used to select a winner; original pass120 TEST results remain unchanged. Earlier stopping cannot be assumed to improve every arm or seed. Independent confirmation remains pending.

Exact initial states/RGB/controllers/hidden arrays and common noise hashes match the references. All numeric traces and120 new videos passed hash/frame/outcome checks. Requested-function resource proxy$0.985, not invoice; startup/build/storage/egress excluded. Source and checkpoint hashes are retained in `evidence/modal/square-early-stop-20261023-v1/`. Bulky files stay on the dedicated LeWAM Volume under `/results/rich_supervision/modal/square-early-stop-20261023-v1/` and `/artifacts/square/square-early-stop-20261023-v1/`. RLM resources and Tool Hang TEST are untouched.

[Fixed protocol](SQUARE_EARLY_RUN.md) · [Original diagnosis](SQUARE_DIAGNOSIS.md).
