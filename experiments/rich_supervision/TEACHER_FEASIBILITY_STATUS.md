# Semantic teacher feasibility

Status: CPU PREPARATION PASSED; one image GPU smoke is waiting for Square scoring to finish. Local supervisor PID27567, app `ap-WOPHwSkqHAec6wJJwqtHON`.

All96 fixed Tool Hang Q crops (48 TRAIN/48 validation) match the raw source; pinned model/source/crop-bank checksums passed. CPU preparation is retained. The waiting remote controller was cancelled and replaced with local supervision after the observed Square preemption. An initial local lifecycle-RPC stall was preserved and repaired before any GPU submission; no ML stage was retried.

[Fixed protocol](TEACHER_FEASIBILITY_RUN.md). Teacher dependencies are isolated; existing baseline runtime is unchanged. No teacher GPU inference result yet, policy update, TEST access or complete cache. Human-gold semantic quality, geometry sensitivity, native student head integration and C/D pilots remain pending.

`artifacts/teacher/supervisor_status.json` records the wait/stage. The bounded no-ML worker `finish_teacher_feasibility.py` reconciles crops/vectors, builds source-backed figures, stops only exact teacher apps, archives/readbacks and waits for Square report publication before committing/pushing. No concurrent Git publication or final12-fit study.
