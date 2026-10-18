# Full P baseline run

Status: **training running; startup verified**. Final results are not available yet.

The original trainer entered its fp32 loop; the saved startup heartbeat showed
100% GPU utilization. The local launcher exited successfully and Modal still
reported one worker in an ephemeral detached app. The agent is going idle after
committing this record, as requested. No epoch result is claimed by startup.

[Modal app](https://modal.com/apps/kevork-ysulahian/main/ap-0bOVJNlpE6tY08VbomeoBx) ·
call `fc-01M58ANC0V5TMNXVGP4N89N71P` · submitted `2026-10-18T20:18:45.864062+00:00`.

```mermaid
flowchart LR
    A["Pinned source + data checks: PASSED"] --> B["120-epoch TC training: RUNNING"]
    B --> C["50 native-task evaluation episodes"]
    C --> D["Final checkpoints + results on Volume"]
```

The original TC model/loss schedule runs with seed 42, batch 64, fp32, ten
warmup epochs, and all 1,336 training batches per epoch (160,320 expected updates).
Mmap, four workers, and prefetch two use the profiled resource settings. Run name:
`p_tc_seed42-20261019-v1`. One L4, four CPU cores, 32 GiB host RAM; no retries or auto-resume.

Training is estimated around 13 hours, with measured uncertainty and evaluation
adding time; the [forecast](THROUGHPUT_REPORT.md) is not a fixed finish time.
The worker allows at most 18 hours for training and 90 minutes for evaluation,
within a 20-hour function timeout plus startup allowance. The user authorized
this single full reference run and asked the agent to go idle after startup.

The local launch process exits after submission. Modal's detached app owns the
remaining work. Upstream `durable_sync` atomically replaces epoch checkpoints
on the independent Volume `lewam-rich-supervision-storage`:

- Checkpoints: `/checkpoints/p_tc_seed42-20261019-v1/`.
- Progress/logs/final receipts: `/results/rich_supervision/modal/seed42-20261019-v1/baseline/`.
- Evaluation results/videos: `/eval/lewam_policy/p_tc_seed42-20261019-v1/`.

Inspect progress without submitting another job:

```bash
/home/hero/RLM_test/.venv/bin/python -m modal volume get \
  lewam-rich-supervision-storage \
  /results/rich_supervision/modal/seed42-20261019-v1/baseline/progress.json -
```

Do not rerun the launch command to check status. A source snapshot and app/call
IDs are committed in `evidence/modal/seed42-20261019-v1/`. Current working-tree
status files can change after submission; the snapshot preserves executed code.

G1 stays open until full training and evaluation finish and their evidence is
reviewed. Failed, collapsed, nonfinite, or truncated fits do not become a complete
baseline. No rich-supervision arms or teacher jobs have been started.
