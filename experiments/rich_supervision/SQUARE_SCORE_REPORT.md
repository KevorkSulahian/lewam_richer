# Square: checkpoint and feedback candidates

All480 declared new validation attempts completed;120 original pass120/exec5 recordings are reused. No training or TEST rerun.

![Measured success](figures/square_score_success.png)

Exploratory per-arm validation ranking: vanilla: pass120, exec5, scores[24, 24]; location: pass120, exec5, scores[21, 23]. Ranking averages both seeds; ties retain the original reference, then fewer replans, then later checkpoint. No automatic promotion or test claim follows.

| Candidate | New | Pass120/exec5 reused | Gained | Lost | Net |
|---|---:|---:|---:|---:|---:|
| location_p120_e1_s170007 | 17/30 | 23/30 | 1 | 7 | -6 |
| location_p120_e1_s70007 | 21/30 | 21/30 | 1 | 1 | +0 |
| location_p120_e2_s170007 | 19/30 | 23/30 | 1 | 5 | -4 |
| location_p120_e2_s70007 | 20/30 | 21/30 | 1 | 2 | -1 |
| location_p60_e5_s170007 | 22/30 | 23/30 | 3 | 4 | -1 |
| location_p60_e5_s70007 | 21/30 | 21/30 | 3 | 3 | +0 |
| location_p90_e5_s170007 | 18/30 | 23/30 | 1 | 6 | -5 |
| location_p90_e5_s70007 | 21/30 | 21/30 | 3 | 3 | +0 |
| vanilla_p120_e1_s170007 | 17/30 | 24/30 | 1 | 8 | -7 |
| vanilla_p120_e1_s70007 | 19/30 | 24/30 | 2 | 7 | -5 |
| vanilla_p120_e2_s170007 | 18/30 | 24/30 | 1 | 7 | -6 |
| vanilla_p120_e2_s70007 | 19/30 | 24/30 | 2 | 7 | -5 |
| vanilla_p60_e5_s170007 | 17/30 | 24/30 | 0 | 7 | -7 |
| vanilla_p60_e5_s70007 | 17/30 | 24/30 | 2 | 9 | -7 |
| vanilla_p90_e5_s170007 | 20/30 | 24/30 | 2 | 6 | -4 |
| vanilla_p90_e5_s70007 | 21/30 | 24/30 | 4 | 7 | -3 |

Six checkpoint hashes/configs were locked after strict native loading and reproduction of all4,390 offline validation decision points per checkpoint. The new five-action policy adapter produced exact original actions/noise/proposals on32 TRAIN images; shorter execution buffers and replan counts passed checks. All480 numeric/video recordings are reconciled against recorded success, frame counts, source hashes and initial state/RGB/controller/hidden fields. Policy noise uses the original episode/decision-index seeds. With changed cadence, equal decision indices occur at different physical times; no action/noise equality at every physical step is claimed.

The first remote CPU controller was preempted by Modal after the audit and first scored batch. Its exclusive-start guard stopped the automatic restart. A local supervisor retained the completed stages. A later workspace restart interrupted that supervisor after300 episodes; a restartable cloud controller retained all300 and finished only the six remaining batches. No completed or partially scored stage was retried. The cloud report export failed on a missing figures directory after all ML work finished; workspace readback created that directory and regenerated reports using saved results only. Original failures, sources and child-call receipts are preserved.

[Watch all600 recordings, including reused references](http://127.0.0.1:4190/)

![First fixed validation case](figures/square_score_first_validation.gif)

The same30 validation starts are reused at two noise seeds and across many candidate settings; they are not independent datasets or training replicas. Candidate tuning can overfit this validation set. Original Square TEST has already been opened and is not used for this selection; Tool Hang TEST remains sealed. A reproducible improvement needs independent training replication and separately frozen final confirmation. All unfavorable outcomes are retained. Native400-action budgets and8 flow steps are unchanged.

Requested-function resource proxy$5.187, not invoice; startup/build/storage/egress and unrecovered preempted remote-controller cost excluded. [Fixed protocol](SQUARE_SCORE_RUN.md); evidence under `evidence/modal/square-score-20261023-v1/`. Bulky videos, numeric streams and source checkpoints remain outside Git on dedicated LeWAM storage. Semantic teacher and verified corrective actions remain separate gated work; RLM resources untouched.
