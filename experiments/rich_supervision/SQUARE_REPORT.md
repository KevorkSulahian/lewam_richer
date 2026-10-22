# Square: full-length vanilla versus location supervision

**Measured:** one matched training pair completed all120 full passes and all320 declared simulator rollouts.

![Native success](figures/square_success.png)

| Partition | Arm | Noise70007 | Noise170007 |
|---|---|---:|---:|
| validation | vanilla | 24/30 | 24/30 |
| validation | location | 21/30 | 23/30 |
| test | vanilla | 43/50 | 39/50 |
| test | location | 36/50 | 36/50 |

| Location versus vanilla | Gained starts | Lost starts | Net |
|---|---:|---:|---:|
| test_170007 | 3 | 6 | -3 |
| test_70007 | 3 | 10 | -7 |
| validation_170007 | 2 | 3 | -1 |
| validation_70007 | 4 | 7 | -3 |

Both models start from identical fresh native LeWAM weights, with no Tool Hang/pretrained weights. Each saw every17,180 eligible TRAIN start exactly120 times:32,280 optimizer updates and2,061,600 presentations per model. The native action-flow, latent-dynamics and SIGReg objectives remain active, and the entire native model trains. Primary endpoints were fixed at pass120 before scoring.

Both training-only geometry heads have the same capacity, initialization and learning rate. Vanilla discards their native gradients; the location arm applies nonzero auxiliary gradients capped at10% for both encoder/keypoints and projector. Separate clipping prevents the diagnostic head from changing vanilla’s native update. Discarded real-data preflight verifies exact disabled-mode loss, gradients, buffers and optimizer update. No coordinates/head enter inference.

![Learning curves](figures/square_learning.png)

The split holds out whole demonstrations:120 TRAIN /30 validation /50 TEST. Exact duplicate initial states, RGB and trajectories stay together. Normalization and geometry scaling use TRAIN only. TEST has no training images or geometry cache and was opened for final inference only after both fits and independent checks passed. Two noise seeds reuse the SAME starts;200 TEST recordings are50 distinct demonstrations, not200 independent cases. One training seed does not establish reproducible superiority. This tests unseen demonstration starts within Square, not unseen tasks, objects or cameras.

[Watch validation inference](http://127.0.0.1:4188/validation/) · [Watch every TEST attempt](http://127.0.0.1:4188/test/)

![First fixed TEST start](figures/square_first_test_demo.gif)

Source data:200 proficient-human demonstrations /30,154 steps from the pinned robomimic Square1.5 release. Embedded collection metadata says1.5.0; this experiment uses robosuite1.5.1/MuJoCo3.8.1 and rerenders the source states. All12 TRAIN expert controls passed the required10/12 gate. Initial module-mount and live/restored RGB failures remain preserved. A separate six-state diagnosis and persistent shadow renderer repaired preparation with unchanged thresholds and exact original split/RGB fingerprints. Geometry is simulator supervision, not human annotations or a reproduction of published Square scores.

Independent checks reconcile source/state/image/target identities,480 geometry probes, every training row/order/gradient record, full checkpoint state, matching inference initial fields and common noise bytes, numeric traces and all320 videos. Requested-function resource proxy: **$16.062**, not an invoice; image build/startup/storage/egress excluded. No automatic checkpoint promotion, additional training seeds, joint multitask or Tool Hang TEST access.

[Fixed protocol](SQUARE_RUN.md) · [Numeric evidence](evidence/modal/square-from-scratch-20261022-v1/comparison.json) · [Independent CPU verification](evidence/modal/square-from-scratch-20261022-v1/weights_verification.json)

Bulky sources/cache/checkpoints/traces/videos stay outside Git on `lewam-rich-supervision-storage`, under `/square/square-from-scratch-20261022-v1/prepared_v2/`, `/results/rich_supervision/modal/square-from-scratch-20261022-v1/` and checkpoint policies in the fit summaries. Final report/viewer archive: `/artifacts/square/square-from-scratch-20261022-v1/`. RLM resources/ledgers are untouched.
