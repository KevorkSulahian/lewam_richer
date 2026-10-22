# Square checkpoint and feedback comparisons

Status: RUNNING under durable local supervisor PID25733, app `ap-RKY4B1GD8ILtgAE2IhK9zV`.

The original CPU controller was preempted by Modal after the six-checkpoint/native-loss audit and first scored30-episode batch passed. Its restart guard stopped resubmission. Original failure and successful batch are retained; the continuation submits only the remaining15 declared cases, never scored retries. Source/native evaluation and fixed contract are unchanged.

[Fixed protocol](SQUARE_SCORE_RUN.md); `evidence/modal/square-score-20261023-v1/` preserves original and continuation source/call receipts.480 new validation attempts total;120 original pass120/execute5 references reused. No fit, TEST access or automatic promotion.

`artifacts/square_score/supervisor_status.json` records the active batch. The bounded no-ML completion worker `finish_square_score.py` verifies all numeric/video evidence, builds the20-method/600-recording visual comparison, archives/readbacks, verifies shutdown of both exact score apps, then commits/pushes. Its external automation status/started receipt records state and PID. Original source/checkpoints and RLM resources remain untouched.
