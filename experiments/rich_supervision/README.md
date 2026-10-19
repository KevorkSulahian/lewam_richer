# Rich-supervision experiment workspace

The Modal runtime/data bootstrap is complete. Tool Hang was downloaded and
verified; CUDA, simulator rendering, 16 original TC training updates, checkpoint
reload, and two rollouts passed. Sustained throughput and RAM/VRAM profiling are also complete; the full baseline is complete: **39/50 task successes (78%)** after 120 epochs.

- [Current implementation status](IMPLEMENTATION_STATUS.md)
- [Bootstrap results and limitations](BOOTSTRAP_REPORT.md)
- [Visual throughput report and measured baseline budget](THROUGHPUT_REPORT.md)
- [Full baseline learning curves and results](BASELINE_REPORT.md)
- [Released TC checkpoint comparison and inference videos](INFERENCE_COMPARISON.md)
- [Completed three-seed reference comparison](THREE_SEED_REFERENCE.md)
- [Held-out Q pipeline and validated simulator tool targets](Q_PIPELINE_REPORT.md)
- [Current three-seed reference and bounded pilot scope](NEXT_STAGE_EXECUTION.md)
- [Completed baseline run](BASELINE_RUN.md)
- [Full baseline manifest](baseline_P_manifest.json)
- [Modal commands and resource limits](MODAL_RUNTIME.md)
- [Full implementation plan](IMPLEMENTATION_PLAN.md)

## Local audit and helper checks

From `/home/hero/lewam_richer/lewam`:

```bash
.venv/bin/python -m pytest tests/rich_supervision -q
.venv/bin/python scripts/rich/audit.py --help
.venv/bin/python scripts/rich/inspect_data.py --help
```

The local `.venv` is an isolated audit/test environment. It does not contain
the GPU/simulator stack; the canonical runtime runs on Modal. The historical
local audit therefore reports incomplete runtime readiness. Its receipts are
separate from the completed real-data Modal prepare/smoke results.

The HDF5 inspector reads source bytes, every action row, episode boundaries,
and first/last images per episode/view. It does not claim to decode all frames;
the completed remote upstream decompressor performed that separate check.

```bash
.venv/bin/python scripts/rich/inspect_data.py \
  --dataset /path/to/toolhang.h5 \
  --output /path/to/toolhang_inspection.json \
  --expected-sha256 98a2578938aae6175a1ab1d28ce308bee45ecda1d662f4109998dfe6e04fca0b
```

Compressed images require `hdf5plugin`, installed in the Modal runtime.

## Provenance and remaining work

The full native checkout is pinned to `f57659f`; original tracked files remain
unchanged. Rich additions are optional helper modules and launch scripts.
Source history and the earlier import snapshot are documented in
[upstream_audit.md](upstream_audit.md).

`protocol.json` records the verified dataset revision/hash and completed
bootstrap. The Q split, training-only statistics, crop plumbing and simulator tool-box cache are frozen and validated.
The seed-7 A/B-oracle training and inference path is implemented; its first GPU pilot is running after the completed
P reference evaluations (ours: 78.0 ± 2.0%; released checkpoint: 55.3 ± 10.1%, sample SD across three evaluation draws). Teacher configuration availability does not establish
successful image inference. Human-reviewed labels, teacher diagnostics, full-length Q training
and the final four-arm study remain pending.

Synthetic test receipts are marked explicitly and never count as real-data or
rollout evidence. The completed Modal receipts use real benchmark data.
