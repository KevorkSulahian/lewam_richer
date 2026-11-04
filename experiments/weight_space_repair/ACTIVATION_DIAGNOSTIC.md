# Exploratory activation intervention

Status: completed exploratory diagnostic; not a repair result or confirmation.

The runner analyzed 12 already-exposed cases (the first three indices in each
frozen/candidate outcome group) at saved-video frames 0, 20, and 50. For each of
the 36 observations, it independently zeroed the output of each action-stream
QKV, attention-output, and MLP module in the four transformer blocks, using the
same encoded history and initial action-flow noise as baseline. This is a
fixed-input intervention on decoded, lossy H.264 frames; it is not exact replay
of policy observations. No simulator actions, optimizer updates, or LLM calls
were made.

All 108 component ablations per outcome group changed the predicted action.
The `state_out` negative control preserved actions exactly for all 9
observations in each group. Mean relative action change (`relative_l2`) for the
most affected component in each group was:

| Outcome group | Largest component | Mean relative action change |
|---|---|---:|
| Frozen failure, candidate success | `blocks.3.out_action` | 0.2744 |
| Both failure | `blocks.3.mlp_action` | 0.2356 |
| Frozen success, candidate failure | `blocks.1.out_action` | 0.2984 |
| Both success | `blocks.2.out_action` | 0.2344 |

These intervention effects show that the tested modules influence direct
action predictions on these inputs. Comparable effects occur in both success
and failure groups, so this selected sample does not identify a
failure-specific component or establish a failure mechanism. Zeroing a module
is also an intentionally large intervention, not a sparse weight repair.
Nothing here demonstrates closed-loop benefit, causal failure localization,
generalization, or eligibility for Paper 1 claims.

Reproducibility:

- External output directory: `artifacts/research_v2/weight_space_repair_activation_v1/`
- Results JSON SHA-256: `3dbe77b495dca02916fb75fbb2177b82983b425d16e6b5152022847754077236`
- Input manifest SHA-256: `4dcb4148d02b4a715ba864350e0a2507b25f6799a9006cdb1cb504a53340b4d9`
- Checkpoint SHA-256: `9a4b1e2971ef8009336af3e9787d6c013a34e847f8ad46ab6ccaa2ab228d32ae`
- Model config SHA-256: `44d2fba95193d31b43d0cf2e43d147e4f7346ae4968a4cee0056e2c7e77a854b`
- Panel records SHA-256: `2cccf530be0c06006ef19a3fd2fb6d19735a8bc2d147249cf2ba7dd96d3cf458`
- Panel completion SHA-256: `7edc029bdfe8c8a710abfc969bce220bbd94e95ab99f8486866c17972c22363b`
