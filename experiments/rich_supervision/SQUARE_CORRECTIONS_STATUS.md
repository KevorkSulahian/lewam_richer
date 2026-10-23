# Square corrective-data study

Status: **TRAIN data and GPU parity verified; both20-pass copies complete; matched native evaluation running on Modal**.
The durable queue runs the fixed240 new validation rollouts and visual publication.
No learned-policy improvement is claimed yet.

![Qualified correction source and experiment flow](figures/square_corrections_pipeline_status.png)

| Step | Measured evidence / remaining work |
|---|---|
| Keep the best execution setting | Original ordinary pass120, execute5; reused validation24/30 at each noise seed |
| Qualify independent corrections | **Passed:**14/16 clean,13/16 disturbed,12 successful matched pairs with measured miss>=5mm |
| Collect policy-visited TRAIN states | Complete:96 fixed prefixes,19 takeovers,17 verified completions;15 matched-control traces across11 TRAIN starts and1,343 fitting windows passed the independent audit |
| Matched fine-tuning | Both complete:7,160 updates and exact20-fold ordinary coverage each; every corrective window received85–86 presentations; common initial weights and anchor order verified |
| Compare native completion | Queued: both copies at passes10/20, same30 validation starts/two noise seeds;240 new recordings plus60 reused references |
| Visual publication | Cloud figures, paired comparison and inference viewer queued; final browser/readback/shutdown/Git publication follows |

The controller scores above qualify a **TRAIN data source**. They are not learned
model scores. All unsuccessful controls and interventions remain in the ledger;
success alone does not make a trace eligible when its matched clean control fails.
The height trigger measures rise above the original recorded initial pose. It can
include partially progressed grasps; the absolute-height audit found4 of15 takeovers with an existing grasp and2 with
a prior sustained grasp and4cm lift above a settled reference. Every selected
height/window reproduced exactly, with no selection/training change. Windows
overlap; the source breadth is15 trajectories across11 TRAIN starts. The six-second takeover rule does not establish that the frozen policy would fail
if allowed the whole400-action episode.

![Native training and validation curves](figures/square_corrections_component_losses.png)

![Verified TRAIN source](figures/square_corrections_data_source.png)

![One verified policy-to-controller source example](figures/square_corrections_source_example.png)

Both learned branches start from the same completed ordinary Square pass120 and
retain its normalization. Every one of17,180 ordinary starts appears once per pass
for20 passes:7,160 updates and343,600 ordinary presentations per branch, plus114,560
supplementary presentations. At the largest permitted correction pool, each new
start receives18–19 presentations. Control receives ordinary pickup windows;
treatment receives verified corrective windows. No privileged pose inputs are
added to learned inference.

Active queue: [Modal app](https://modal.com/apps/kevork-ysulahian/main/ap-bvZu2fvwl6P3ry2BJLZhFl),
controller `fc-01M5MP4R97W1BJ519Q0DWG6TNP`, queue `pipeline-v5`.
Its receipt is in
[evidence](evidence/modal/square-corrections-20261023-v1/call_controller_engineering-v5-reachable-placement_pipeline-v5.json).
Do not duplicate submitted stages. Cloud ML/report work survives a workspace
restart. Final browser checks and Git publication use
`scripts/rich/finish_square_corrections.py`; they must be verified explicitly.

The pre-inference collection gate caught an incorrect pass60 hash copied alongside
the intended pass120 path. The expected hash was corrected against existing
pass120 audit/outcome files and direct Volume readback. The source file never
changed; zero policy actions or fitting updates preceded the failure. All five
failed-stage files were archived and independently read back before releasing the
empty stage slot. This repair does not rerun scored inference or source qualification.
Earlier failed controller versions and exact shutdown receipts are preserved.

Correct pass120 file SHA-256:
`9a4b1e2971ef8009336af3e9787d6c013a34e847f8ad46ab6ccaa2ab228d32ae`.
Configuration SHA-256:
`44d2fba95193d31b43d0cf2e43d147e4f7346ae4968a4cee0056e2c7e77a854b`.

Raw RGB/actions/states/videos, data and checkpoints remain outside Git on dedicated
Modal Volume `lewam-rich-supervision-storage`. Main evidence prefix:
`/results/rich_supervision/modal/square-corrections-20261023-v1/`.
Original checkpoint:
`/checkpoints/square_vanilla_square-from-scratch-20261022-v1/lewam_best.pt`.

Nine local contract tests and the independent native CPU window/mask checks passed.
Curated-data checks and repeatable native loss/gradient parity passed. The actual fitting pool has1,343 corrective starts; the20-pass schedule gives each85–86 supplementary presentations (now verified by the final coverage audit).
The fixed requested-function reservation stays below$30; it excludes startup,
build, storage and egress and is not an invoice. Each GPU function is single-use
with no minimum idle allocation. Final exact-app/container shutdown is checked
after completion. One fitting seed and repeatedly inspected validation are
exploratory; no TEST access, automatic promotion or RLM resource changes.
