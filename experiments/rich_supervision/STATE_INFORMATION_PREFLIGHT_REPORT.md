# State inputs reach the native action predictor

**The approved CPU wiring check passed.** This is an engineering result on two
recorded TRAIN histories, not a trained state-assisted policy or a success score.

```mermaid
flowchart LR
    S[59 causal physical-state features] --> A[State adapter]
    V[Native image-history latents] --> F[History fusion]
    A --> F
    F --> P[Existing native action predictor]
    P --> C[Measured state-dependent action output]
```

| Check | Measured outcome |
|---|---|
| Zero-initialized adapter | Original predicted action chunk reproduced exactly |
| Adapter final-layer gradient at initialization | Nonzero; norm14.3141 |
| State-input gradient after discarded nonzero adapter perturbation | Nonzero; norm0.124886 |
| Maximum action change after state ablation with the temporary adapter |0.0205154 in normalized action units |
| Changed state in a masked history slot | Zero action effect |
| Source model weights/buffers | Unchanged |
| Optimizer updates / simulator actions / closed-loop rollouts |0 /0 /0 |
| Trained/deployable models saved | None |

The gradient magnitudes depend on the arbitrary diagnostic readout and feature
scaling; they are not measures of policy quality. The action difference is in
normalized model units, not a physical distance or an improvement percentage.

This establishes that the added features have a usable computational path to
actions in this **adapter-augmented** LeWAM variant. It rules out the narrow claim
that this implementation necessarily ignores the new input. It does not prove
that training can use the information effectively, that success improves, or
that the image-only architecture alone already accepts simulator state.

The only samples were `demo_0` and `demo_1`, history rows1/2. Four TRAIN rows were
used for provisional normalization inside this discarded check; real training
must fit normalization on the complete approved TRAIN partition and validate the
full extraction/join. No future labels, TEST observations or teacher phases were
provided. Native source/model/checkpoint hashes are retained in the receipt.

The exact app `ap-4OUGYoQXFyiaDzGT8zszjP` is STOPPED with zero own containers.
The result and metadata were archived to the dedicated LeWAM Volume and read back.
The run used no GPU and completed within its900s execution/600s startup bounds.
The approved$0.25 allowance is consumed; this is not an authorization to train or
run another preflight. Requested-resource estimates are not a reconciled invoice.

[Native measurements](evidence/modal/state-information-preflight-v1/wiring.json) ·
[Archive/shutdown proof](evidence/modal/state-information-preflight-v1/readback.json) ·
[Bounded study plan and remaining work](STATE_INFORMATION_TEST_PLAN.md)
