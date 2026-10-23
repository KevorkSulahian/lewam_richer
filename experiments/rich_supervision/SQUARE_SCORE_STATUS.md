# Square checkpoint and feedback comparisons

Status: RUNNING ON MODAL. Cloud app `ap-2TIg7cowcnJrzcvpQXJOFx`, controller `fc-01M5KXFJY4SQEK4WKS625B2E31`.

300 original episodes are retained. The workspace server restart killed the local supervisors; the next completed30-episode batch was reconciled from its saved stage/call before continuation. Only six remaining fixed batches/180 episodes are submitted by the restartable cloud controller. The first newly resumed batch has actual episode receipts and all54 protected upstream files pass source verification. No completed or partial scored stage is retried.

Read [cloud continuation](CLOUD_CONTINUATION.md) and [fixed protocol](SQUARE_SCORE_RUN.md). `evidence/modal/score-teacher-cloud-20261023-v1/` records source/launch/call receipts. The corresponding durable status is `/results/rich_supervision/modal/score-teacher-cloud-20261023-v1/controller_heartbeat.json` and final `controller_summary.json` on dedicated LeWAM Volume. The old external local automation files are stale and their processes are dead.

The cloud controller also queues the original teacher image smoke and CPU-only numeric/video verification, charts, viewer and archive readback. Browser QA, final Git publication, local viewing and exact-app shutdown receipts remain pending workspace readback. GPU functions scale down automatically with no idle minimum. No fit, TEST access, checkpoint promotion or RLM changes.
