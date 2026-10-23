# Square corrective-data experiment

**Measured result:** frozen 48/60 (80.0%); ordinary +20 43/60 (71.7%); corrective +20 40/60 (66.7%). Retain the frozen model.

The primary comparison uses the fixed pass-20 endpoints on the same 30 validation starts and two action-noise settings. One fine-tuning seed and repeated validation make this an exploratory result.

Updated 2026-10-23T19:48:16.261687+00:00. Measured results below; pending stages are labelled explicitly.

Qualification: **passed**. {"control_successes": 14, "miss_successes": 13, "paired_distinct_demos": 12, "passed": true, "requirements": {"controls": 14, "misses": 12, "paired_distinct": 12}}

![TRAIN correction qualification](figures/square_corrections_qualification.png)

| Model | Noise 70007 | Noise 170007 | Mean |
|---|---:|---:|---:|
| Frozen (reused) | 24/30 | 24/30 | 80.0% |
| Control +10 passes | 23/30 | 21/30 | 73.3% |
| Control +20 passes | 22/30 | 21/30 | 71.7% |
| Corrective +10 passes | 21/30 | 20/30 | 68.3% |
| Corrective +20 passes | 20/30 | 20/30 | 66.7% |

![Native completion and paired outcomes](figures/square_corrections_completion.png)

![Learning curves](figures/square_corrections_learning.png)

Primary comparison: corrective +20 versus control +20. Gained/lost starts: `{"70007": {"gained": ["demo_106", "demo_25", "demo_71", "demo_92", "demo_99"], "lost": ["demo_110", "demo_113", "demo_116", "demo_174", "demo_196", "demo_31", "demo_36"], "net": -2}, "170007": {"gained": ["demo_99"], "lost": ["demo_105", "demo_92"], "net": -1}}`.

All checkpoints remain exploratory: one fitting seed, two action-noise seeds, and repeatedly inspected validation starts. No new TEST inference or automatic promotion. Training mixture losses have different supplementary targets; compare their trends with care.

Collection: `{"attempts": 96, "controls_sha256": "b71fb6354af491882341630b56b3bbb9b93a0f53fe3f4f1af7bee66619b2cf09", "corrected": 17, "eligible": 19, "records_sha256": "890bad2ee0c6c72ecef813bcca68adc896c06cc0af056c3f4994cfbd1ee13270", "status": "passed"}`.

Start weights: `9a4b1e2971ef8009336af3e9787d6c013a34e847f8ad46ab6ccaa2ab228d32ae`. Original TRAIN-only normalization is preserved. Simulator poses are collection supervision only; learned inference uses images.

Raw data, videos and checkpoints are outside Git in Modal Volume `lewam-rich-supervision-storage`, under `/results/rich_supervision/modal/square-corrections-20261023-v1/` and the separate `/checkpoints/square_{control,corrective}_square-corrections-20261023-v1/` folders.

![Native objective component curves](figures/square_corrections_component_losses.png)

The fixed TRAIN takeover trigger measures a 4 cm rise above the recorded original initial pose. Among the 15 selected continuations, 4 already had a grasp at takeover and 2 had previously achieved a sustained grasp with 4 cm lift above the settled reference. Height/window reconstruction error was 0.0 m; no training selection changed.

![Verified TRAIN data source](figures/square_corrections_data_source.png)

![Representative TRAIN continuation](figures/square_corrections_source_example.png)

[Interactive inference comparison](http://127.0.0.1:4192/) · [full measured comparison](evidence/modal/square-corrections-20261023-v1/comparison.json).
