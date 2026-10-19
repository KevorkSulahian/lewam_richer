# Implementation status

**Current part:** P three-seed reference complete; Q data and oracle-supervision pipeline verified; first seed-7 A/B-oracle GPU pilot running.
**G0 technical readiness:** passed on Modal using real benchmark data.
**G1 baseline reference:** passed for seed 42; **39/50 task successes (78%)**.
**Released author TC checkpoint:** evaluated on the same seed-42 starts; **33/50 (66%)**. See the [paired inference report](INFERENCE_COMPARISON.md).
**Teacher inference:** not run. **B-oracle supervised pilot:** running; no result claimed yet.
**P three-seed reference:** ours 78.0 ± 2.0%, released checkpoint 55.3 ± 10.1% (sample SD of evaluation draws). See [the completed report](THREE_SEED_REFERENCE.md).

**Q preparation:** 120/30/50 grouped episode partitions; 56,849 training-only action rows;
four-crop bank; 2,400 training + 300 validation simulator tool boxes; zero test labels.
The [Q pipeline report](Q_PIPELINE_REPORT.md) records the passed alignment and real-data gradient checks.
The core human-annotated B gold gate remains pending; this pilot is separately named B-oracle.

The existing Modal profile works. Run `bootstrap-20261018-v2` completed on
2026-10-18; its app has no running containers. No local GPU is required.
See the [bootstrap report](BOOTSTRAP_REPORT.md) and [visual throughput report](THROUGHPUT_REPORT.md) for evidence and limitations. The [active baseline run](BASELINE_RUN.md) records the detached job and storage paths.
Earlier terminal DNS/approval failures and the first image-build failure are
historical records, not current blockers.

## Completed implementation

- Full native checkout of upstream `f57659fb26858082975794d37a8f3d380ddc1fa7`
  on branch `rich-supervision-native`. Original upstream model, trainer, and config files remain unchanged.
  The earlier verified source-import branch/tag is preserved.
- Read-only source/runtime auditing, strict atomic JSON receipts, HDF5 schema
  inspection, canonical frame hashes, episode coverage, source IDs, action
  finiteness checks, and explicit synthetic-input handling.
- Separate Modal app, persistent Volume, pinned simulator source revisions,
  CUDA/EGL image, immutable Hub acquisition, decompression, bounded training and
  evaluation, checkpoint hashes, and local evidence retrieval.
- Reused the RLM project's SDK/profile without changing its experiment files,
  volumes, results, or budget ledgers. No credential values were copied.
- Draft protocol and read-only Physical AI reuse inventory.
- Optional trainer profiler with CUDA timing, data-loader wait, checkpoint/commit
  timing, five-second GPU/workload-RAM samples, and exact sampled frame equality.
- Reproducible PNG/SVG research figures, measured budget scenarios, and a completed
  full P baseline manifest. GitHub pushes and visual-report preferences are
  recorded in tracked `AGENTS.md`.

## Actual validation

| Check | Result |
|---|---|
| Local integrity/audit/helper/profile/baseline/results/Q tests | 72 passed; Torch module skipped locally |
| Pinned Modal Q tests | 10 passed, including Torch joins, gradients and optimizer/RNG replay |
| Real-data Q native-model check | Equal disabled-mode losses/gradients; nonzero final-latent auxiliary gradient |
| Upstream data tests on Modal | 9 passed |
| Tool Hang acquisition | 5,030,456,346 bytes; pinned revision and LFS SHA-256 verified |
| Dataset inspection | 200 episodes, 95,962 frames; all action rows finite |
| Scene-camera decompression | All 95,962 frames decoded and NPY hashed |
| CUDA | NVIDIA L4, Torch 2.8.0+cu128; allocation passed |
| Tool Hang simulator | Reset, render, and 20 random steps passed |
| Original TC training path | 16 real updates, finite losses, checkpoints saved |
| Checkpoint reload and TC evaluation | Two real episodes completed; 0/2 success |
| Sustained TC profile | 256 train + 256 validation batches; 224 steady measurements per phase |
| HDF5/decompressed frame equivalence | All episode boundaries + 64 fixed random rows byte-identical |
| RAM and VRAM | CUDA peaks recorded; procfs RAM proxy inconsistent, actual host peak unavailable |
| Full P baseline | 120 epochs in 12.28 h; best val action loss 0.28403 at epoch 113 |
| Full native TC evaluation | 39/50 successes (78%); recovery completed in 14.08 min |
| Released author TC inference | 33/50 (66%) on matched seed-42 starts; identical saved model configuration; 50 additional videos |
| Shutdown | Training and evaluation workers stopped; checkpoint/result artifacts persist |

The two rollouts validate execution only. Sixteen updates do not train a
benchmark policy. The completed full baseline result below is separate from that engineering
smoke. The first full evaluation attempt was killed (137); evaluation-only
recovery on L40S/96 GiB completed the same 50-episode native invocation. `pip check` reports legacy robot dependency conflicts;
these are retained alongside the successful integration checks. Dataset metadata
does not declare a license. See the report for exact reproducibility notes.

## Evidence

Bootstrap run: `evidence/modal/bootstrap-20261018-v2/` contains prepare/smoke
summaries, dataset manifests, runtime freeze, command logs, checkpoint hashes,
evaluation artifacts, preliminary resource forecast, and the executed source
snapshot. `evidence/modal_connection/bootstrap_v2.log` records the cloud launch.

The completed profile is `evidence/modal/profile-20261018-v3/`, with frozen
source, individual batch timings, telemetry, frame equality, checkpoint/commit
timings, and forecast inputs. V1/V2 retain successful throughput measurements
but missing host-memory accounting. V3 captured per-mapping counters, whose
sum failed consistency checks; the report does not use them as physical RAM.
A minimal CPU probe verified the supported
`/proc/PID/smaps` interface before the final run. These earlier runs remain
separate evidence; no missing memory measurement is represented as zero.

Earlier `evidence/phase0/` receipts describe the local audit environment and
source import. Their missing local CUDA/simulator checks do not describe the
completed Modal runtime. The local `.venv` remains an audit/test environment.

## Next part

1. P seed-0/1 comparisons completed; reference worker stopped before pilot startup.
2. The pilot is running the discarded overfit check and two matched
   seed-7 A/B-oracle short fits; use 20 validation starts, not sealed test starts.
3. Obtain actual human review before core annotated-B gold claims. Teacher diagnostics,
   semantic distillation, full-length Q fits and the final four-arm study remain later work.

The [final visual report](BASELINE_REPORT.md) contains learning curves, the native
success count, checkpoint hashes, source/command evidence, and limitations.

The Q split and oracle cache are frozen. Pilot results, human annotation quality, teacher inference,
and the final study protocol remain unresolved. The four-arm study has not started.

Local checks from the checkout root:

```bash
.venv/bin/python -m pytest tests/rich_supervision -q
```

Cloud stage commands and their resource limits are in [MODAL_RUNTIME.md](MODAL_RUNTIME.md).

See [BASELINE_REPORT.md](BASELINE_REPORT.md) for complete learning curves and the exact checkpoint. Training was performed once.
