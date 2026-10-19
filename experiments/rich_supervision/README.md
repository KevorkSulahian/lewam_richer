# Rich-supervision experiment workspace

**Fine-tuning update:** both 5,120-update fits completed. The primary, action-loss-selected checkpoints scored original **16/20**, ordinary fine-tuning **17/20**, extra tool supervision **15/20**. Both selected epoch 1. Evaluation-only diagnostics of the fixed epoch-20 checkpoints are running; no further training is being launched. All starts were in the source model's pretraining pool.

The previous three authorized next steps are complete: the P checkpoint comparison across three evaluation seeds,
the frozen Q held-out pipeline, and a matched seed-7 A/B-oracle short pilot.

| Experiment | Training and models | Evaluation | Measured result |
|---|---|---|---|
| P reference | Released TC checkpoint vs our full 120-epoch vanilla fit | Shared released pool; 50 starts × evaluation seeds 42/0/1 | Released 55.3 ± 10.1%; ours 78.0 ± 2.0% (sample SD) |
| Q pilot | Fresh identical initialization; vanilla A vs simulator tool-box B-oracle; 1,280 updates each | Same 20 validation starts; seed 70007 | Both 0/20 task success; best val action losses 0.5695 / 0.5724 |
| Q sealed test | 50 whole episodes | Not evaluated | Pending final study lock |

The Q pilot verifies the supervised training/inference path. It does not demonstrate a task-success gain.
Its budget is about 0.8% of the full P fit's update count; P and Q also use different data partitions.
B-oracle's final validation box IoU is 0.356 on 32 retained labeled targets in the fixed validation subset.
Human-reviewed core B, teacher inference, full-length Q training and the final four-arm study remain pending.
Both GPU workers stopped; artifacts persist on the project Modal Volume.

- [Current paired fine-tuning scope](FINE_TUNING_RUN.md)
- [Current implementation status](IMPLEMENTATION_STATUS.md)
- [Bootstrap results and limitations](BOOTSTRAP_REPORT.md)
- [Visual throughput report and measured baseline budget](THROUGHPUT_REPORT.md)
- [Full baseline learning curves and results](BASELINE_REPORT.md)
- [Released TC checkpoint comparison and inference videos](INFERENCE_COMPARISON.md)
- [Completed three-seed reference comparison](THREE_SEED_REFERENCE.md)
- [Q pilot learning curves and paired inference](Q_PILOT_REPORT.md)
- [Inference browser checks](evidence/modal/q-pilot-seed7-20261019-v1/browser_validation.json) and [47-file persistent readback](evidence/modal/q-pilot-seed7-20261019-v1/artifact_verification.json)
- [Requested-compute estimate from measured run windows](evidence/modal/next_stage_compute_estimate.json) (estimate, not invoice)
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
The seed-7 A/B-oracle training and inference path is implemented; the matched seed-7 A/B-oracle pilot completed with 0/20 task successes in both arms.
See the report for learning curves, exact budget, hashes and limitations. Teacher configuration availability does not establish
successful image inference. Human-reviewed labels, teacher diagnostics, full-length Q training
and the final four-arm study remain pending.

Synthetic test receipts are marked explicitly and never count as real-data or
rollout evidence. The completed Modal receipts use real benchmark data.
