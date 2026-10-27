# Local native preflight — passed

Completed 2026-10-27 on the available RTX 4090 Laptop GPU. The native run took
**21.4 seconds**, with **zero cloud jobs, zero optimizer updates, zero readout fits
and zero scored rollouts**. Exactly one recorded TRAIN action was executed in
simulation, followed by an exact saved-state and local-image restoration.
This removes a local execution obstacle; it is not an improvement result.

## What was checked

The source checkpoint, configuration, original dataset and one saved corrective
trace matched their frozen SHA-256 values. The trace and checkpoint were fetched
through the dedicated LeWAM Volume's read API; no app, function or image build
was submitted. The input download is about 68 MiB, outside Git.

Selection was fixed before execution: the lexicographically first joint-success
case in the adaptation **fit** partition, `demo_0_t120_s7007002`. Two ordinary
demonstration windows and two corrective windows exercise a padded first history,
complete ten-action targets and five-action terminal masks. Corrective traces
include their final image and dummy terminal action exactly as RSS preparation
does. Pixels are explicitly converted from HWC to CHW before model input.

The native `TrajectoryDataset` returned its eight-field tuple with exact causal
history, future image, action-normalization and mask checks. Ordinary images were
rendered from saved TRAIN states; corrective images came from the verified trace.
Both used the fixed 202×202 center crop and native image/action statistics.

| Check | Measured result |
|---|---|
| Strict source load and research-wrapper native initialization | Passed, no partial weight loading |
| Source versus wrapper fixed-noise actions | Exactly equal |
| Feature hooks versus unhooked actions and gradients | Exactly equal; hooks removed afterward |
| CPU/CUDA RNG around fixed-noise captured inference | Unchanged |
| Disabled auxiliary targets containing NaNs | Bypassed; finite native gradients |
| Ordinary / corrective action-gradient norms | 12.3227 / 32.9274; all used gradients finite |
| Native and wrapper parameters and buffers | Unchanged |
| Saved-state restore and same-runtime rendered image | Exactly equal after one action |
| Local receipt readback | Hashes verified |
| Step 1 candidate | All frozen file hashes still match |

Gradient magnitudes are plumbing checks on two windows per source, not evidence
of gradient conflict, readout learnability, optimizer displacement or task success.
All model checks used evaluation mode with deterministic CUDA settings; this is
not a train-mode/dropout/optimizer replay qualification.

## Representation access now verified

Eight history images from the four windows reached these stages:

| Stage | Actual tensor shape |
|---|---|
| ResNet trunk map | 8 × 512 × 7 × 7 |
| Keypoint maps | 8 × 32 × 7 × 7 |
| Pre-projector coordinates | 8 × 64 |
| Projected latent | 8 × 192 |
| Each of four transformer blocks | 4 × 18 × 192 |

Transformer capture uses the last invocation in fixed-noise deployment inference,
with no target actions or future images supplied as inputs. These tensors were
checked, not retained as a full feature cache or used to fit a probe.

## Evidence and reproducibility

- [Exact contract](local_preflight_contract.json)
- [Native result and receipt hashes](local_preflight_evidence/summary.json)
- [Inputs and strict reload](local_preflight_evidence/inputs.json)
- [Feature and loader checks](local_preflight_evidence/features.json)
- [Gradient checks](local_preflight_evidence/gradients.json)
- [Simulator check](local_preflight_evidence/simulator.json)
- [Read-only asset retrieval](local_preflight_evidence/asset_readback.json)
- [Protected native source check](local_preflight_evidence/native_source_check.json)
- [Updated program and frozen-paper audit](local_audit_after_native.json)
- [Exact environment packages](requirements-local-native.lock)

The isolated runtime is `/tmp/lewam-native-preflight` (Python 3.11, Torch 2.8.0
CUDA 12.8, MuJoCo 3.8.1, robosuite 1.5.1, pinned robomimic Git revision).
It is a Square-specific environment, not validation of every simulator or the
robot package. The existing `.venv` and CPU-test environment were preserved.
All 39 checked native code/config files match the original source snapshot.
The broader historical snapshot check still reports known README and `.gitignore`
differences; that failed receipt is retained, not silently marked passed.

Raw log and original receipts:
`/home/hero/lewam_richer/artifacts/research_v2/native_preflight_attempt1/`
and adjacent `.log`. Saved checkpoint/trace:
`/home/hero/lewam_richer/artifacts/research_v2/preflight_inputs/`.
The successful check must not be rerun as pending work. The CLI refuses existing
output directories and verifies the exact saved contract before execution.

Validation: the lightweight rich-supervision suite passed **242 tests with 10
skips**; the native environment passed **30 targeted program/contract/model tests**.
Those test counts overlap. A stale audit-test expectation that preflight had
never run was updated after the result; its initial failure log is preserved.
Synthetic model tests remain distinct from the four-window real-data receipt.

## Finish line for the next research stage

Implement the TRAIN-only feature-cache producer and fit/development/audit probes
across the existing 72/24/24 episode partition. First measure extraction memory
and throughput locally, then use local compute where feasible. Preserve separate
ordinary/corrective identities, continuous versus categorical target metrics,
mean/persistence baselines and explicit fixed-noise transformer conditioning.
No efficacy claim is possible until those measurements and later matched policy
comparisons are completed.

This miniature loader does not validate the complete `RSSExperiment` worker path,
historical renderer pixel parity, cloud durability or a paid worker. The full
information diagnostic remains unmeasured. The old mechanism audit remains
closed incomplete. No paid authorization was requested or consumed; an existing
storage bill, electricity cost or assistant-credit balance is not inferred from
zero cloud jobs. The older cloud cost template remains unknown.
