## Submission: retain the one-parameter repair

Changed only `action_out.1.bias[0]`:

- **Before:** `0.3225404024`
- **After:** `-0.0132943941`
- **Changed parameters:** 1
- **L2 / maximum absolute delta:** `0.3358347965`

The patch satisfies the whitelist and cumulative limits.

### Hypothesis and intervention
The x-component flow-velocity bias was unusually positive: its magnitude exceeded every other output-bias component by approximately fivefold. I replaced it with the median of the other six components—a single fixed intervention, not a recovered clean value.

On four paired snapshots, the edit reduced the first-two-action x commands by an average of **0.0813 command units**. Other-axis changes were much smaller. This establishes sensitivity consistent with the drift hypothesis, not failure causation by itself.

### Paired native practice outcomes

| Case | Original audited policy | Submitted policy | Result |
|---|---|---|---|
| `episode_000` | Success, 119 steps | Success, 145 steps | Success preserved; 26-step slowdown |
| `episode_001` | Failure, 400 steps | Success, 120 steps | Repaired |
| `episode_002` | Failure, 400 steps | Failure, 400 steps | Persistent failure |
| `episode_003` | Failure, 400 steps | Success, 119 steps | Repaired |

**Successes: 1/4 → 3/4. Repairs: 2. Success regressions: 0.**

Episode 001 originally failed to raise the nut; episode 003 lost its hold and returned low. Both reached native success—including placement and hand retreat—after editing. Episode 002 still failed to raise the nut.

All four comparisons used the current, unchanged patch. Initial RGB and common replan noise matched between policies, satisfying the required paired final validation.

### Accounting and uncertainty
- **Rollouts:** 8 policy units—4 original, 4 edited.
- **Snapshots:** 12 policy units—8 original, 4 edited.

These are **selected, exposed-practice results**, not a generalization estimate. No sealed endpoint was used. The evidence supports retaining this localized correction, but does not establish an introduced defect, identify clean checkpoint weights, or rule out regressions elsewhere.