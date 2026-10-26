# RSS mechanism audit — stopped incomplete

**Status:** the saved-development behavior analysis is complete; the corrective readout, matched-gradient and saved-state physical-stage diagnostics did not complete. The learnability gate is **unmeasured**, not passed or failed. No variant fit or rollout was launched.

## What is wrong with the project?

The completed policy study gives a reliable negative result: frozen **82%**, ordinary continuation **80%**, primary D **75%** on locked confirmation. D's paired 95% interval was −15.7 to +1.3 points and its +5-point target was not met. No continued arm beat frozen on average. These are historical results, not inputs to this mechanism audit.

The new saved-trace analysis rules out one overly simple explanation: **training did change the policy's executed actions substantially**. It did not produce reliably useful behavior. Among 60 matched seed-7 development attempts, D gained five frozen failures, lost two frozen successes, both succeeded in 42, and both failed in 11. Ordinary continuation's mean normalized action RMS difference was 0.318.

| Outcome group | Attempts | Mean normalized action RMS difference | Median first sustained divergence step |
|---|---:|---:|---:|
| both_fail | 11 | 0.441 | 44.0 |
| both_success | 42 | 0.225 | 45.0 |
| candidate_only | 5 | 0.412 | 53.0 |
| frozen_only | 2 | 0.516 | 40.0 |

| Normalized RMS threshold | Detected | Median first step |
|---|---:|---:|
| 0.05 | 60/60 | 3.0 |
| 0.1 | 60/60 | 45.0 |
| 0.2 | 60/60 | 68.0 |

![Saved behavior divergence](figures/rss_mechanism_divergence.png)

These are descriptive associations. Noise is verified per episode/replan, but later flow draws may differ after behavior changes. Physical-stage reconstruction was not completed, so this analysis does not identify the exact failing task phase or establish causation.

## Interpretation

1. **Better corrections are not automatically better policy training.** Progress-preserving teacher completion and human preference did not translate into a frozen-policy improvement. Success-filtered controller data may still be too narrow, too easy, or insufficiently aligned with robust closed-loop recovery.
2. **Preservation limits damage but does not create new capability.** In the historical study, D scored above B and C above A, yet all remained below frozen on average. This supports preservation as damage control, not as an improvement mechanism.
3. **The corrective data/evaluation overlap limits the conclusion.** The audit population is 131 jointly successful cases over 93 original TRAIN initializations; the source was pretrained on that pool. It does not establish broad recovery generalization.
4. **A broad repeat fit is not justified.** The right unresolved questions are whether visual histories support the teacher's corrective phase/action and whether ordinary and corrective gradients conflict. Those gates remain unmeasured; this report cannot claim that the teacher is unlearnable or that gradients are the cause.
5. **Our diagnostic engineering was insufficiently preflighted.** Four executed attempts failed before the full scientific path completed. The latest passed native matched backward but exposed an unverified saved-artifact path. That is a real process failure, separate from the model result.

## Attempt ledger and spending decision

- v1 `fc-01M5T6V7EE0AKASE9PGNP63KBP`: terminated before Modal task assignment or invocation; app stopped.
- v2 `fc-01M5T73KEC7VFC73GTVEK9RBBH`: CPU/GPU image-normalization mismatch; 24.53 seconds; app stopped, six files read back.
- v3 `fc-01M5TN8NE7HXJ200936SSGK5EB`: passed the repaired device path, then deterministic CUDA required `CUBLAS_WORKSPACE_CONFIG`; 25.53 seconds; app stopped, six files read back.
- v4 `fc-01M5TNQ98BRXPGXWT6YERY1J2R`: visual encoding and fixed-noise prediction passed, then native loader `(batch, metadata)` pairs were treated as tensors; 31.26 seconds; app stopped, six files read back. Matched backward, saved-state restoration and full extraction did not run.
- v5 `fc-01M5W56N7C75B21ZAFGXFAYH45`: loader correction and matched ordinary/corrective backward passed, then saved-state preflight failed on missing `development_frozen_p0_n8107001/outcome.json`; 29.54 seconds; app stopped, six files read back. No preflight receipt or full extraction was produced.

The four executed diagnostic commands total 110.86 seconds. Their measured-duration requested-resource proxy is **$0.0953**, excluding separate startup and **not an invoice**. No actual spending total is inferred. The latest requested-resource bound was $3.611664 within its separate $5 cap.

The final authorization explicitly prohibits another retry. **No corrective readout gate, matched-gradient result, new fit, simulator action, rollout, confirmation/TEST selection, checkpoint promotion or RLM change occurred. No pilot was authorized or launched.** The loader-pair correction passed its native forward/backward check, but the complete native preflight did not pass. The incorrect `fresh-evaluation-v2` rollout path is now corrected to `evaluations`; all 373 saved development artifacts verified read-only with zero new cloud calls. This local repair has not been rerun natively and does not change the failed run or unmeasured gate.

## Evidence

- Machine-readable divergence: `evidence/modal/rss-mechanism-20261025-v1/divergence.json`; downloaded traces and normalization under `artifacts/rss_mechanism/development/`.
- v1 failure: `prelaunch_failure.json`; v2/v3 calls, results, shutdowns and readbacks in `evidence/modal/rss-mechanism-20261025-v1/`; v4 receipts in `evidence/modal/rss-mechanism-completion-20261026-v1/`; v5 receipts in `evidence/modal/rss-mechanism-finish-20261026-v1/`, including `readback.json`, `shutdown.json` and `development_path_audit.json`.
- Raw failed-run logs and receipts: `artifacts/rss_mechanism/cloud/`, `artifacts/rss_mechanism/cloud_v3/`, `artifacts/rss_mechanism_completion/` and `artifacts/rss_mechanism_finish/`; persistent source is the dedicated `lewam-rich-supervision-storage` Volume under `/results/rich_supervision/modal/`.
- `preflight.json`, `readout_audit.json`, `gradients.json` and `development_stages.json` are absent by verified inspection. Their absence is not evidence for either hypothesis.
- Local verification: 213 rich-supervision tests passed, 8 skipped, including loader-pair, rollout-path and final-run contract regressions. Tests and read-only path verification do not substitute for the missing native GPU end-to-end preflight.

Generated 2026-10-26T13:23:27.544564+00:00 from verified saved evidence.
