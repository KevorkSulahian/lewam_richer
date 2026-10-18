# TC throughput and resource forecast

Run `profile-20261018-v3` completed 256 training updates
and 256 validation batches on a single NVIDIA L4.
All recorded losses were finite. Excluding 16 warmup batches per epoch and phase
leaves 224 steady training measurements.
This is a throughput diagnostic; full baseline reproduction remains pending.

![Measured per-batch training and validation latency](figures/tc_profile_latency.png)

| Measured quantity | Result |
|---|---:|
| Training mean / median / p90 | 275.8 / 274.3 / 277.4 ms |
| Validation mean / median / p90 | 94.3 / 93.1 / 95.8 ms |
| Training mean loader wait | 0.21 ms |
| Training steady throughput | 232.0 samples/s |
| CUDA peak allocated / reserved | 5.31 / 5.41 GiB |
| Host RAM | Unavailable: procfs proxy failed consistency check |
| Mean sampled GPU utilization | 65.8% |
| Checkpoint file writes per epoch allowance | 1.09 s |
| Measured final Volume commit | 1.11 s |
| Profile command elapsed | 128.67 s |

The CUDA wrapper preserves upstream model/loss math, random draws, and sample
selection. Synchronization adds diagnostic overhead. The short run caps both
train and validation at 128 batches per epoch, uses two epochs, and leaves the
upstream ten-epoch warmup setting intact. Four workers, prefetch two, and mmap
replace upstream storage/loader defaults. No rich supervision is enabled.

Container cgroup RAM counters were not exposed. The fallback reads process-tree
PSS fields from `/proc/PID/smaps`. In this runtime the reported PSS sum reached
143.46 GiB, above the configured 32 GiB worker allocation,
with PSS equal to RSS. That proxy fails a consistency check and is not used as
physical host RAM or a headroom estimate. Raw counters remain in telemetry;
`resource_forecast.json` records their assessment. The 32 GiB allocation passed
the bounded workload but is not a measured full-run peak guarantee. GPU
utilization is sampled every five seconds across training, validation, and startup.

## Full baseline planning

![Full baseline time and resource cost scenarios](figures/tc_baseline_forecast.png)

| Scenario | Worker hours incl. contingency | Requested compute cost |
|---|---:|---:|
| Low | 13.42 | $16.69 |
| Central | 15.71 | $19.54 |
| High | 17.86 | $22.21 |

The calculation uses 85,466 training and 9,496
validation sample starts, 1,336 and
149 batches per epoch, respectively,
and 160,320 optimizer updates across 120 epochs.
It includes one seed-42 evaluation block of 50 episodes. Evaluation timing comes
from the prior two-episode smoke, including its startup; trained policy horizons
can differ. Each scenario includes all three checkpoint writes every epoch and
an approximate commit allowance. Startup is derived from this command's residual
and cold-batch excess. Low/central/high use p10/mean/p90 batch timings plus
0%/15%/30% contingency; they are planning scenarios, not confidence intervals.

The requested worker is L4 + four physical CPU cores + 32 GiB host RAM, about
$1.244/hour at [Modal resource prices](https://modal.com/pricing) checked
2026-10-18. Build/function initialization, persistent storage, egress, and
account-specific adjustments are excluded. This is not a bill or spending cap.

## Evidence and next run

- [Profile summary](evidence/modal/profile-20261018-v3/profile/profile.json),
  [batch timings](evidence/modal/profile-20261018-v3/profile/batch_timings.json),
  [telemetry](evidence/modal/profile-20261018-v3/profile/telemetry.json),
  [checkpoint timings](evidence/modal/profile-20261018-v3/profile/checkpoint_timings.json).
- [Bytewise HDF5/decompressed frame equality](evidence/modal/profile-20261018-v3/profile/frame_equivalence.json)
  checks every episode boundary plus 64 fixed random rows; it is a sampled
  equivalence check, not a second complete decode.
- [Forecast assumptions and arithmetic](evidence/modal/profile-20261018-v3/resource_forecast.json)
  record the inputs and source hashes. SVG versions of both figures are in
  `figures/`, and `scripts/rich/report_profile.py` reproduces this report.

The full P seed-42 run should use the unchanged TC schedule: 120 epochs,
batch size 64, fp32, warmup ten epochs, unrestricted batches, and a fresh run
directory. Keep the profiled mmap/four-worker/prefetch-two resource settings.
Preserve the existing dependency/version warnings documented in
[BOOTSTRAP_REPORT.md](BOOTSTRAP_REPORT.md). A full training/evaluation result
is still required before marking G1 complete.
