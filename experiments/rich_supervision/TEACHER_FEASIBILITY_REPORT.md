# Semantic teacher technical feasibility

The isolated image/cache smoke passed. **Semantic usefulness and G4 remain pending.** No policy was trained or evaluated.

| Measured check | Result |
|---|---:|
| Exact Q image crops |96 (48 TRAIN /48 validation)|
| Embedding dimension |768|
| Same-runtime repeat maximum component error |0|
| Vector norm range |1.000000–1.000000|
| Warmed image throughput |11.86/s|
| Peak allocated GPU memory |3.876 GiB|
| Policy updates / TEST access |0 / no|

![Actual validation inputs](figures/teacher_smoke_inputs.png)

![Measured image similarity](figures/teacher_smoke_similarity.png)

The completed CPU preparation was retained when its waiting controller was moved to local supervision after the observed Square controller preemption. Only one image GPU smoke was submitted; no completed ML stage was retried.

The frozen teacher uses image+text modules in BF16, with audio disabled, exact whole-observation Q crops and no box-conditioned selection. All source/crop/model/runtime identities and separate TRAIN/validation shards passed numeric/checksum readback. Repeated inference is checked only within this pinned runtime; no cross-hardware identity is claimed. Two unreviewed phrases test the text API; they are not a semantic evaluation.

The matrix does not show whether the embeddings capture the tool's task-critical position or orientation. Reviewed retrieval against challenging alternatives, verified pose-sensitivity probes, complete cache extraction, native student projection-head integration, C/D pilots and the full12-fit study remain unimplemented or gated. Improved embeddings or cosine alignment alone would not establish improved task completion.

[Fixed protocol](TEACHER_FEASIBILITY_RUN.md). Model/checkpoint bytes, exact crops, cache vectors and logs remain on dedicated LeWAM storage; Git contains small receipts and figures. Human-gold and expert-correction gates remain pending. RLM resources are unchanged.
