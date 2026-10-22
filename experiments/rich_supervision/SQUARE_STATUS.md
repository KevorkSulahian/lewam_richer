# Square specialist study

Status: RUNNING under detached Modal app `ap-vxwTZoD190IbwllQdVeFZV`.

The unscored32-step native-policy check passed. Vanilla completed its first full17,180-start TRAIN pass (269 updates) and began pass2; fresh initial weights match the preflight hash, with no pretrained initialization. Every pass also checks all4,390 validation starts. The fixed controller continues vanilla through120 full passes, then the matched location arm through120 full passes, independent verification and320 held-out native inference recordings. No model task-success score exists yet.

Measured setup:12/12 expert controls succeeded and all10 canonical tests passed; disabled-mode native loss/gradients/buffers/optimizer updates are exact. Each model will make32,280 updates and see every eligible TRAIN start120 times. Estimated duration2.83 hours per model plus evaluation; requested-function resource proxy estimate$36.854, bound<$80 (not invoice).

`scripts/rich/finish_square.py` is the local bounded completion worker; inspect external `artifacts/square/automation_status.json` and `automation_started.json` for its state/PID. It submits no ML, reconciles all results, builds/validates the visual report and inference players, archives/readbacks artifacts, stops exact Square apps and commits/pushes. It stops on unexpected errors or concurrent guarded edits. User stop requests supersede background work. Do not duplicate single-use stages.

[Fixed contract](SQUARE_RUN.md) · [Startup evidence](evidence/modal/square-from-scratch-20261022-v1/startup_verification.json). Extra training seeds, joint multitask, Tool Hang TEST and RLM changes remain unlaunched.
