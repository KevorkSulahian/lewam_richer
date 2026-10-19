# Full P baseline run

Status: **training complete; evaluation recovery running**.

All 120 epochs finished in 12.28 hours. The original worker was killed with
SIGKILL/137 during the initial 50-environment evaluation; its exclusive lease
prevented retraining when Modal attempted a replacement. Best validation action
loss: 0.28403 at epoch 113. Trained checkpoint hashes are preserved.

[Learning curves and training results](BASELINE_REPORT.md) ·
[Recovery Modal app](https://modal.com/apps/kevork-ysulahian/main/ap-zzGSHgOF5BiEPlsDvkeMad) ·
[Original training app](https://modal.com/apps/kevork-ysulahian/main/ap-0bOVJNlpE6tY08VbomeoBx).

Recovery runs evaluation only on L40S / 96 GiB host RAM / eight CPU cores,
keeping the trained checkpoint, seed 42, 50 environments, native task success,
and initialization/budget protocol unchanged. No training is repeated.

```mermaid
flowchart LR
    A["Pinned source + data checks: PASSED"] --> B["120-epoch TC training: COMPLETE"]
    B --> C["50 native-task evaluation episodes: RECOVERY RUNNING"]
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

The original local launch process exited after submission. Modal's detached app owns the
remaining work. Upstream `durable_sync` atomically replaces epoch checkpoints
on the independent Volume `lewam-rich-supervision-storage`:

- Checkpoints: `/checkpoints/p_tc_seed42-20261019-v1/`.
- Progress/logs/final receipts: `/results/rich_supervision/modal/seed42-20261019-v1/baseline/`.
- Evaluation results/videos: `/eval/lewam_policy/p_tc_seed42-20261019-v1/`.

Inspect progress without submitting another job:

```bash
/home/hero/RLM_test/.venv/bin/python -m modal volume get \
  lewam-rich-supervision-storage \
  /results/rich_supervision/modal/seed42-20261019-eval-v2/baseline_eval/progress.json -
```

Do not rerun the launch command to check status. A source snapshot and app/call
IDs are committed in `evidence/modal/seed42-20261019-v1/`. Current working-tree
status files can change after submission; the snapshot preserves executed code.

G1 stays open until full training and evaluation finish and their evidence is
reviewed. Failed, collapsed, nonfinite, or truncated fits do not become a complete
baseline. No rich-supervision arms or teacher jobs have been started.

The recovery receipt is `evidence/modal/seed42-20261019-eval-v2/baseline_eval_call.json`. Do not treat the stale original evaluation heartbeat as a live worker.
