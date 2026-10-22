# Semantic teacher: isolated image/cache feasibility

Run `teacher-image-smoke-20261023-v1`. Authorized by the user's “start doing it”
continuation on 2026-10-23. This is technical feasibility, not the full G4 gate.

- Teacher `google/embeddinggemma-2`, revision
  `914f7f89142e33e77833254d9c9b90c3cef7303b`; weight SHA-256
  `197a32965d4b1105faf060417baa899e193fb73cd401f42ec9295234d5553d79`.
  Existing cached bytes match the pinned Hugging Face LFS SHA-256. Transfer only
  model files, never credentials. Record every uploaded file hash.
- Separate image: Python3.11, Torch2.8.0/torchvision0.23.0 CUDA12.8,
  Transformers5.20.2, SentenceTransformers6.2.0, Pillow12.0.0,
  h5py3.15.1, hdf5plugin6.0.0. Preserve the resolved pip-freeze receipt.
  Baseline and RLM environments remain unchanged.
- Disable audio, use frozen eval/inference mode in BF16 on L40S, produce full
  768-dimensional normalized float32 vectors. Never FP16. Load local files only;
  no remote code. Follow the model card's image placeholder API without task
  prefixes. Text smoke uses two disclosed, unreviewed phrases.
- CPU preparation reads only TRAIN/validation image rows from the existing
  Tool Hang Q split. Hash the benchmark bytes; verify selected decoded RGB
  against raw HDF5. Fixed population: first four episodes per partition,
  fractions0/.5/.9 of each eligible trajectory, every one of four Q crops:
  48 TRAIN and48 validation images. No boxes select frames or crops. No TEST
  image access, label review or policy updates.
- Q split-file SHA-256 `7a756920335af6bbbaefcccca11196b0d906bfb0bd6f06dc2549e9c008c8298c`;
  crop-bank SHA-256 `e8162e7d139c8254ff078990591363d7a6f2df00c5f32d4ad2eab51d13358b2f`.
- Strict cache keys include dataset, split/partition, episode/frame, camera,
  source RGB, exact crop geometry/RGB/bank, preprocessing, teacher weights and
  revision, resolved runtime, precision and dimension. Atomic shards fail on
  missing/stale/duplicate/mismatched/nonfinite/non-unit entries. Cache readers
  import no teacher or network client. TRAIN and validation stay separate.
- Exact same four image inputs repeated in the same pinned runtime must differ
  by at most2e-4 per component. Norm tolerance2e-3; all96 image vectors and two
  text vectors finite and768D. Preserve throughput and peak allocated memory.
- CPU preparation may overlap scoring. Request the teacher GPU only after
  `square-score-20261023-v1` completed all declared stages successfully. At most
  one teacher GPU call,1200s; one600s CPU preparation; controller bounded40000s.
  No retries. Requested-function resource proxy capped below$3 excluding
  startup/build/storage/egress; not an invoice. Dependencies/image build can fail
  before any inference; preserve that failure rather than substitute a model.
- Preserve source/checkpoint hashes, logs, failures, vectors and selected crops
  on dedicated LeWAM Volume; Git gets source, small receipts and visual report.
  Verify archival readback; stop only this exact new app. Commit/push milestones.

The validation similarity matrix is a descriptive diagnostic, not pose accuracy
or reviewed retrieval performance. Human-gold retrieval/hard-negative quality,
geometry sensitivity against verified pose targets, full-population extraction,
native student projection-head integration/calibration, C/D pilots and final
12-fit study remain gated and unlaunched. A successful technical smoke alone
does not establish useful semantics or improved task completion.

Primary references: [pinned model card](https://huggingface.co/google/embeddinggemma-2/blob/914f7f89142e33e77833254d9c9b90c3cef7303b/README.md),
[SentenceTransformers6.2.0](https://pypi.org/project/sentence-transformers/6.2.0/),
[Transformers5.20.2](https://pypi.org/project/transformers/5.20.2/).
