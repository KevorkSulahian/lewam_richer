# Modal runtime and acquisition

## Existing account

The Modal SDK is already installed in `/home/hero/RLM_test/.venv/bin/python`.
Its active profile is `rsb-research`, with credential fields present in the
existing user configuration. Values are neither copied into this repository
nor attached to remote containers. No RLM experiment files, volumes, budgets,
or results were modified.

The user explicitly requested Modal for this experiment. `protocol.json` now
records that provider and permits the bounded setup/smoke stages. Local GPU
availability is not a prerequisite for this execution design.

## Implemented workflow

`modal_lewam.py` defines the `lewam-rich-supervision` app and the new independent
`lewam-rich-supervision-storage` persistent Volume.

1. Build a Python 3.11 runtime, using the upstream dependency specification,
   an explicit CUDA 12.8 Torch/torchvision pair, EGL system packages, and pinned
   robomimic/DexMimicGen sources. Clone the full pinned upstream LeWAM revision
   remotely and overlay the optional audit/runner helpers.
2. On a CPU worker, resolve Tool Hang to an immutable Hub revision, require
   its LFS SHA-256, download `toolhang.h5`, verify bytes, record source terms as
   returned by metadata, inspect real frames/actions, and decompress the scene
   camera. Keep source data and frame arrays on the Volume.
3. Persist runtime package versions and dependency-check output, and run the
   upstream decompressed-data tests. The upstream installer intentionally uses
   `--no-deps` for old robot package requirements; dependency-check findings
   remain visible rather than silently changing the released simulator pins.
4. On a single L4 worker, check CUDA and Tool Hang reset/render/step behavior.
   Run two short epochs capped at eight training updates each, with the
   original model architecture and fp32/batch64 settings, then evaluate two
   initializations through the TC policy path.
5. Return small receipts/logs locally. Keep HDF5, decoded frames, checkpoints,
   and videos on the Volume, with committed progress and source/checkpoint
   hashes.

This is an engineering smoke run. It does not produce a trained paper baseline
or a meaningful two-episode benchmark success estimate. The full TC run follows
measured throughput and runtime validation.

## Resource limits

| Stage | CPU cores | Host RAM | GPU | Function timeout |
|---|---:|---:|---|---:|
| Prepare | 4 | 16 GiB | None | 2,400 seconds |
| Smoke | 4 | 32 GiB | One L4 | 1,200 seconds |
| Profile | 4 | 32 GiB | One L4 | 900 seconds |
| Full P baseline + initial evaluation | 4 | 32 GiB | One L4 | 20 hours |

All stages allow one container per function, zero automatic job retries,
single-use workers, a two-second scale-down window, and a separate 600-second
startup limit. The controller runs stages sequentially and cancels unfinished
calls when its bounded wait fails. It deploys no web server or minimum idle GPU.

Using the [Modal resource prices](https://modal.com/pricing) inspected on
2026-10-18, the sum of requested function-time GPU/CPU/RAM maxima is about
$0.63 before startup/build/storage/egress and any account-specific differences.
This is a planning calculation, not a bill or a guaranteed total spend ceiling.
No large A/B/C/D training allocation has been launched or charged by this code.

## Run command

From `/home/hero/lewam_richer/lewam`:

```bash
/home/hero/RLM_test/.venv/bin/python -m modal run modal_lewam.py \
  --stage bootstrap \
  --run-id YOUR_NEW_UNIQUE_RUN_ID \
  --output-dir experiments/rich_supervision/evidence/modal
```

`--stage prepare` runs acquisition/CPU checks only. `--stage smoke` uses prepared
data on the same Volume. A run ID is claimed exclusively for each stage; after
an actual failed cloud call, use a new run ID to preserve its failure evidence.
Local output directories are also created exclusively. Do not blindly rerun
an uncertain submission: inspect a saved call ID first.

## Completed execution

Run `bootstrap-20261018-v2` completed prepare and GPU smoke successfully on
2026-10-18. Its [report](BOOTSTRAP_REPORT.md) links acquisition, environment,
training/evaluation, and checkpoint evidence. The app's container list was
empty after completion; no idle GPU service remains.

The real dataset was downloaded, SHA-256 checked, inspected, and fully decoded.
Tool Hang reset/render/step and a 16-update TC training plus two-episode
evaluation smoke passed on an L4. All 43 local tests and nine upstream data
tests passed. The sustained profile and resource forecast now pass; the full 120-epoch baseline remains pending. Smoke success is not baseline policy success.

Historical terminal DNS/approval failures are retained in
`evidence/modal_connection/connection_probe.json` and `launch_attempt.json`.
The first image-build failure and corrected CMake order are retained in
`build_failure_01.json` and the successful V2 source snapshot. These are no
longer launch blockers. See the report for legacy dependency conflicts and the
dataset/installed environment version mismatch.

## Sustained profile

Run `profile-20261018-v3` completed 256 real TC updates and validation batches.
The [visual report](THROUGHPUT_REPORT.md) includes measured throughput,
RAM/VRAM, checkpoint overhead, and full-baseline resource scenarios. Earlier
V1/V2 runs preserve the host-counter availability investigation.

For a new run ID:

```bash
/home/hero/RLM_test/.venv/bin/python -m modal run modal_lewam.py \
  --stage profile --run-id YOUR_NEW_UNIQUE_RUN_ID \
  --output-dir experiments/rich_supervision/evidence/modal
```

Use `--dry-run` to resolve work without submitting a remote function (Modal still
creates an ephemeral app and function definitions). The profiler script also
supports `--dry-run` without importing Torch or touching data. It leaves the
upstream trainer unchanged, synchronizes CUDA for timing, caps both phases at
128 batches per epoch for two epochs, and excludes 16 warmup batches per phase
per epoch from steady summaries.

Rebuild the standalone research figures/report using the existing plotting
interpreter; this command submits no cloud work:

```bash
/home/hero/RLM_test/.venv/bin/python scripts/rich/report_profile.py \
  --run experiments/rich_supervision/evidence/modal/profile-20261018-v3 \
  --output-dir experiments/rich_supervision \
  --smoke-run experiments/rich_supervision/evidence/modal/bootstrap-20261018-v2
```

## Authorized detached full baseline

The user authorized the full P run on 2026-10-19. Launch exactly once with a
fresh run ID; a baseline submission returns after saving its app/call IDs:

```bash
/home/hero/RLM_test/.venv/bin/python -m modal run --detach modal_lewam.py \
  --stage baseline --run-id seed42-20261019-v1 \
  --output-dir experiments/rich_supervision/evidence/modal
```

`--detach` is required for the submit-only baseline path to survive local exit,
as described in [Modal app lifecycle documentation](https://modal.com/docs/guide/apps).
The worker keeps the upstream TC schedule and model/loss code, with no profiler
wrappers: 120 epochs, batch 64, fp32, warmup ten, no batch cap, seed 42. It then
runs 50 full-trajectory native-task episodes using the best checkpoint.

Upstream `durable_sync` mirrors completed checkpoint files using temporary files
and atomic replace from an ephemeral local run directory to the Volume. The
parent commits progress/logs about every 30 seconds. Checkpoints survive local
client exit; automatic worker retries/resume are disabled because upstream
resume does not restore all RNG state. A nonfinite loss, collapse stop, or an
incomplete final epoch prevents the run from being labeled complete or evaluated
as a completed baseline.

Training has an 18-hour command limit, evaluation a 90-minute limit, and the
function a 20-hour limit plus a separate 600-second startup allowance. These are
execution bounds, not an exact 13-hour duration or billing guarantee. The
measured forecast is in `THROUGHPUT_REPORT.md`. No A/B/C/D study is launched.

## Evaluation-only recovery

The original 32 GiB worker was killed (SIGKILL/137) during 50-environment
evaluation after all 120 training epochs completed. Recovery uses one L40S,
eight CPU cores, and 96 GiB host RAM; the native evaluation command is unchanged.
The worker verifies the completed training epoch and all checkpoint hashes,
archives incomplete evaluation artifacts without deletion, and requires all
50 boolean native episode outcomes. Its function timeout is 90 minutes,
subprocess limit 75 minutes, and automatic retries remain disabled.

```bash
/home/hero/RLM_test/.venv/bin/python -m modal run --detach modal_lewam.py \
  --stage baseline_eval --run-id YOUR_NEW_UNIQUE_EVAL_ATTEMPT \
  --trained-run-id seed42-20261019-v1
```

Do not submit a duplicate recovery to check status. The active attempt is
`seed42-20261019-eval-v2`. The full training function is not called by this stage.

Recovery `seed42-20261019-eval-v2` completed successfully: 39/50 successes (78%),
844.87 seconds command time, with the original checkpoint hash unchanged.
Its worker has shut down. See [BASELINE_REPORT.md](BASELINE_REPORT.md).

## Released TC checkpoint inference

The separate `LeWAM/lewam-toolhang-tc` model is available. The organization
listing supersedes the older reproduction guide's GR-only checkpoint list.
`modal_checkpoint_eval.py` pins revision `2bbc3ab88e3ce5cec0e2479735ec24fedf130853`,
checks the published weights hash, strictly loads the model, verifies the same
dataset/evaluator, and evaluates seed 42 with the original 50-episode TC command.
It performs no training. Its L40S/96 GiB/8 CPU worker has a 45-minute function
cap, a 35-minute evaluation limit, zero retries and no idle allocation.

Run `authors-tc-seed42-20261019-v2` completed **33/50 (66%)** in **791.15 seconds**
of evaluation command time. The first launch failed before inference because
an imported launcher file was not mounted; that call was cancelled and the
explicit dependency mount fixed in V2. These are not repeated valid evaluations.
The completed GPU worker has stopped.

The [comparison report](INFERENCE_COMPARISON.md) includes matched outcomes,
research figures, deterministic success/failure examples and animated previews.
To regenerate its viewer and retrieve the 100 native videos:

```bash
/home/hero/RLM_test/.venv/bin/python scripts/rich/report_inference.py \
  --author-run experiments/rich_supervision/evidence/modal/authors-tc-seed42-20261019-v2 \
  --output /home/hero/lewam_richer/artifacts/inference_comparison --upload
```

`--upload` stores the viewer and cropped agent-camera clips on this project's
Volume under `/artifacts/inference_comparison/authors-tc-seed42-20261019-v2/`.
The original native videos remain under `/eval/lewam_policy/` for each checkpoint.
The local viewer is served at `http://127.0.0.1:4173/`. Additional evaluation seeds
0 and 1 and the richer-supervision study have not been launched.
