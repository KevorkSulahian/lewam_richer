# Recovery plus location: training active

Run `recovery-location-fullpass-20261021-v2` passed preparation and began the
recovery-only control fit on Modal. Startup receipt:200 updates,12,800 action-window
presentations during pass1. This is startup verification, not a completed result.
Each arm must complete **ten exact full passes** of58,623 eligible examples:
586,230 presentations and9,160 updates, including all120 TRAIN demonstrations and
seven accepted recovery traces. Checkpoints, per-row counters and curves are persisted
at every pass. Primary endpoints are fixed at pass10.

The corrected preparation has zero encoder output AND gradient mismatch before
and after an update when both paths use128-image batches; tolerances were unchanged.
All21 fixed recovery RGB checks are pixel-exact. Nine canonical remote tests passed
without skips;104 local tests passed with9 optional-dependency skips. Ordinary labels
remain simulator-version proxies. Original P normalization/config and pretraining
exposure are preserved. Neither fit starts from a prior supervised checkpoint.

The detached controller app is
[ap-TTcmyxXiwBOAoZht7Pls74](https://modal.com/apps/kevork-ysulahian/main/ap-TTcmyxXiwBOAoZht7Pls74).
It sequences recovery-only, recovery+location, independent CPU checks and four native
validation evaluations. The frozen60 recordings are reused,120 new rollouts are
planned. No new results or claims of improvement yet. No scored retries, TEST labels,
sealed-test evaluations or final four-arm study. RLM resources remain separate.

The local bounded completion worker `scripts/rich/finish_recovery_location.py`
never submits ML. It waits for success, reads back numeric/video evidence, builds
charts and all180 inference recordings at port4186, checks desktop/mobile playback,
archives/readbacks results, stops only this exact app and commits/pushes. Inspect
`/home/hero/lewam_richer/artifacts/recovery_location/automation_status.json` and
`automation_started.json` before any recovery. It stops on a gate failure or concurrent
guarded edit; user stop requests supersede background work. Never duplicate a fit.

The first preparation-only v1 run stopped on a parity check that mixed native
batch4 with cached batch128. No fit or scored rollout ran. Its source, error, cost
and complete cache remain preserved; v2 reused the cache with byte-identical hashes.
See [frozen contract](RECOVERY_LOCATION_RUN.md) and the v1/v2 evidence folders.
Bulky cache/resume/checkpoint/trace/video files remain outside Git on dedicated
Volume `lewam-rich-supervision-storage` under
`/results/rich_supervision/modal/recovery-location-fullpass-20261021-v2/recovery_location/`.
