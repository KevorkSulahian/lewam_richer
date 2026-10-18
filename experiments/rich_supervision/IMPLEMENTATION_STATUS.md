# Implementation status

**Current part:** Part 2 runtime/data bootstrap completed; full P baseline pending.
**G0 technical readiness:** passed on Modal using real benchmark data.
**G1 baseline reproduction:** not completed.
**Teacher inference and rich-supervision training:** not run.

The existing Modal profile works. Run `bootstrap-20261018-v2` completed on
2026-10-18; its app has no running containers. No local GPU is required.
See [bootstrap report](BOOTSTRAP_REPORT.md) for evidence and limitations.
Earlier terminal DNS/approval failures and the first image-build failure are
historical records, not current blockers.

## Completed implementation

- Full native checkout of upstream `f57659fb26858082975794d37a8f3d380ddc1fa7`
  on branch `rich-supervision-native`. Original tracked files remain unchanged.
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

## Actual validation

| Check | Result |
|---|---|
| Local integrity/audit/helper tests | 43 passed |
| Upstream data tests on Modal | 9 passed |
| Tool Hang acquisition | 5,030,456,346 bytes; pinned revision and LFS SHA-256 verified |
| Dataset inspection | 200 episodes, 95,962 frames; all action rows finite |
| Scene-camera decompression | All 95,962 frames decoded and NPY hashed |
| CUDA | NVIDIA L4, Torch 2.8.0+cu128; allocation passed |
| Tool Hang simulator | Reset, render, and 20 random steps passed |
| Original TC training path | 16 real updates, finite losses, checkpoints saved |
| Checkpoint reload and TC evaluation | Two real episodes completed; 0/2 success |
| Shutdown | App container list empty after completion |

The two rollouts validate execution only. Sixteen updates do not train a
benchmark policy. Full baseline training and a meaningful success-rate estimate
remain outstanding. `pip check` reports legacy robot dependency conflicts;
these are retained alongside the successful integration checks. Dataset metadata
does not declare a license. See the report for exact reproducibility notes.

## Evidence

Current run: `evidence/modal/bootstrap-20261018-v2/` contains prepare/smoke
summaries, dataset manifests, runtime freeze, command logs, checkpoint hashes,
evaluation artifacts, preliminary resource forecast, and the executed source
snapshot. `evidence/modal_connection/bootstrap_v2.log` records the cloud launch.

Earlier `evidence/phase0/` receipts describe the local audit environment and
source import. Their missing local CUDA/simulator checks do not describe the
completed Modal runtime. The local `.venv` remains an audit/test environment.

## Next part

1. Measure at least 100 steady-state TC updates and checkpoint overhead on the
   selected L4 runtime. The eight-update warm epoch supports only a preliminary
   forecast, currently roughly 10–14 GPU hours for 120 epochs before overhead.
2. Record the full baseline resource envelope and run unmodified P training
   (seed 42, 120 epochs), then the prescribed TC evaluation. Save a separate
   baseline manifest; do not reuse the smoke checkpoint as a trained baseline.
3. Implement Q episode splits, training-only statistics, exact frame/crop joins,
   and annotation export/review; then grounding A/B and teacher-gated C/D pilots.

The proposed Q split, auxiliary weights, annotation quality, teacher inference,
and final study protocol remain unresolved. The four-arm study has not started.

Local checks from the checkout root:

```bash
.venv/bin/python -m pytest tests/rich_supervision -q
```

Cloud stage commands and their resource limits are in [MODAL_RUNTIME.md](MODAL_RUNTIME.md).
