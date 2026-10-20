# Frozen-policy replay diagnostic

The previous unchanged policy scored 16/20 and then 13/20 under the same nominal
setup. This diagnostic examines the first 32 actions only. **It does not add or
replace any full-task score.** Historical scores and their uncertainty remain intact.

**Measured:** all six saved numeric trace files are identical through this prefix,
including actions, pre-action states, initial raw images and the recorded controller
and hidden arrays. Explicit seeds and deterministic GPU settings did not change
this prefix. **The 16/20 versus 13/20 discrepancy remains unexplained.**

![Measured repeat agreement and divergence](figures/replay_prefix_diagnostic.png)

| Setting · two repeats | Restored state | Initial raw image | Initial controller | Hidden MuJoCo arrays | All 32 actions | All 32 states |
|---|---:|---:|---:|---:|---:|---:|
| Current setup | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 |
| Explicit seeds | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 |
| Seeds + deterministic GPU | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 |

Each count is environments identical across the two repeats, out of the same twenty
starts. “All 32” requires equality at every recorded index, not just the first.
States are recorded immediately before each action: initial state through the state
before action index 31. The state after the final action is not in this trace.
Controller and hidden-array columns cover the fields declared in the sidecar;
they are not a claim to serialize every internal simulator variable. State curves
combine native state components with different units and are diagnostic magnitudes.

- **Current setup:** first action difference `[step, environment, action coordinate]`: `None`; largest finite action difference `0`. First state difference: `None`. First policy-input image difference `[step, environment]`: `None`. (`None` means no observed difference in this prefix.)
- **Explicit seeds:** first action difference `[step, environment, action coordinate]`: `None`; largest finite action difference `0`. First state difference: `None`. First policy-input image difference `[step, environment]`: `None`. (`None` means no observed difference in this prefix.)
- **Seeds + deterministic GPU:** first action difference `[step, environment, action coordinate]`: `None`; largest finite action difference `0`. First state difference: `None`. First policy-input image difference `[step, environment]`: `None`. (`None` means no observed difference in this prefix.)

## Existing historical recordings

![Read-only video comparison](figures/replay_recorded_video_audit.png)

The first 128 decoded frames were compared for all twenty old/current reference
video pairs, after verifying all forty original MP4 hashes. This is a read-only
comparison of existing evidence. MP4 is lossy: differences can reflect compression
and future-frame context as well as scene changes. These curves do not identify a
raw-state divergence or a causal mechanism. See [all frame-level measurements](evidence/modal/replay-prefix-20261020-v2/replay_diagnostic/recorded_video_audit.json).

## What was controlled

Current setup preserves the original unseeded simulator behavior. Explicit seeds fix
Python, NumPy and Torch process RNGs; assign constructor seeds 71000+i to robosuite's
private RNG; and seed global NumPy/Python immediately before environment reset.
The third setting additionally enables strict deterministic Torch algorithms and
CuDNN settings. Every policy uses the existing flow seed 70007. These are bundled
engineering interventions, not an isolated estimate of each RNG source's effect.

The checkpoint bytes, twenty-start order, scene-image policy, native action units,
success predicate and protected source files remain unchanged. The diagnostic caps
World execution to 32 actions and disables videos. Initial raw simulator images are
read separately from initial policy images: the latter are supplied by the dataset
in this evaluator. Instrumentation reads values without advancing physics or updating
controllers; all six runs use the same instrumentation.

The original P policy already saw these demonstrations. The sealed fifty-episode
partition is untouched. There was no training, policy selection, retry of valid runs,
or final four-arm study. Six prefix runs represent 120 short trajectories on twenty
unique starts, not 120 independent tasks or complete task attempts.

## Preserved engineering failure and continuation

V1 completed both current-setup repeats, then the first seeded process failed before
any actions because ToolHang rejects a seed keyword. Its error, sources and two valid
prefixes are retained. V2 seeds the supported MujocoEnv base constructor through the
sidecar, asserts each actual constructor seed, and runs only the four unfinished
prefixes. No valid current-setup trajectory was rerun to choose a preferred result.
The base-seeding adapter has a regression test for the restricted task signature.

Combined V1/V2 requested-function compute proxy: **$0.44**, not an
invoice. The initial compatibility failure is included, not hidden in the budget.

## Interpretation limits and next step

The current-setup repeats matched through the 32-action prefix. Their private
simulator RNG states differed in all twenty environments, while the recorded initial
state, controller fields, hidden arrays and images matched. Therefore unseeded RNG
state alone did not produce a divergence in this measured prefix. Do not describe
the seed adapter as a demonstrated fix for the historical success discrepancy.

[Cross-setting numeric comparisons](evidence/modal/replay-prefix-20261020-v2/replay_diagnostic/cross_setting_comparison.json)
also compare the existing first seeded and deterministic traces with current-setup
repeat 0; they introduce no additional simulator attempts.

Use these measurements to locate the first divergence. A seeded prefix that agrees
is evidence for that prefix in these containers, not full-task determinism or
proof that RNGs caused the historical three outcome flips. Full-trajectory replay
and one-variable interventions are separate follow-up experiments. Do not begin
larger fine-tuning or revise old success comparisons on the strength of this check.

Each repeat pair ran within one container. The runtime repair used a second Modal
container for the remaining settings; no GPU UUID was collected, so distinct physical
GPU coverage is unknown. The original worker summary's “one device/container” limit
is interpreted per repeat pair; it is not a claim that all six processes shared one
container. See [scope clarification](evidence/modal/replay-prefix-20261020-v2/replay_diagnostic/scope_clarification.json).

## Evidence

- [Declared diagnostic scope](REPLAY_DIAGNOSTIC_RUN.md), [raw compact measurements](evidence/modal/replay-prefix-20261020-v2/replay_diagnostic/summary.json),
  [protected-source verification](evidence/modal/replay-prefix-20261020-v2/replay_diagnostic/protected_source_verification.json).
- Original checkpoint SHA-256: `f6656e2cddeaf3879bad42fffff585238f1896347b8a46ba0d4f76627ac4c7e0`.
- Numeric traces: Modal Volume `lewam-rich-supervision-storage`,
  `/results/rich_supervision/modal/replay-prefix-20261020-v2/replay_diagnostic/*/traces.npz`.
  Their hashes and sizes are in [persistent artifacts](evidence/modal/replay-prefix-20261020-v2/replay_diagnostic/persistent_artifacts.json).
- [Combined measured compute proxy](evidence/modal/replay-prefix-20261020-v2/replay_diagnostic/total_compute_estimate.json), not an invoice;
  image-build/storage/egress excluded. RLM jobs, files, volumes and ledgers stay separate.
