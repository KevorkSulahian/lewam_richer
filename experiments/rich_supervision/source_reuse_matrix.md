# Physical AI source reuse audit

Read-only source root: `/home/hero/auto_label_xai_plan_bundle`.
The inventory with exact file hashes and observed COCO counts is
`evidence/phase0/reuse_inventory.json`. No excavator labels have been joined
to Tool Hang. Availability does not establish gold-label quality or permissions.

Paths below are relative to that source root.

| Component | Availability | Proposed reuse | Evidence path / limitation |
|---|---|---|---|
| COCO export and image identities | Exists; requires adapter | Import bounding boxes using explicit benchmark frame keys and RGB hashes. | `gpt6_video_annotation/src/gpt6_video_annotation/exports.py`; current schema uses video assets rather than benchmark episode rows. |
| Mask/box geometry | Exists; requires coordinate audit | Reuse tested conversion ideas, with crop-aware Tool Hang tests. | `gpt6_video_annotation/src/gpt6_video_annotation/geometry.py`; units and transform conventions must be checked. |
| Atomic receipts and file hashing | Exists | Adapt small provenance patterns without importing the annotation dependency graph. | `gpt6_video_annotation/src/gpt6_video_annotation/storage.py`. |
| Astra/SAM/tracking workflow | Exists; not selected for benchmark | Assess local proposals only after Tool Hang inventory and quality audit. | `gpt6_video_annotation/src/gpt6_video_annotation/tracking.py`, scene modules, and closeout; hosted inference remains disabled. |
| Embedding cache/runtime | Exists; requires isolation | Adapt revision/dtype/cache-validation practices; implement exact observation-crop targets. | `gpt6_video_annotation/src/gpt6_video_annotation/retrieval/encoding.py`; existing path supports video/adapters and is not a drop-in LeWAM image teacher. |
| Scene contracts | Exists; requires ontology mapping | Reuse provenance fields, not excavator classes. | `gpt6_video_annotation/src/gpt6_video_annotation/scene/contracts.py`. |
| Review decisions | Exists; not independent benchmark gold | Retain receipt conventions; obtain new Tool Hang human decisions. | `docs/gpt-6/full-video-user-acceptance.json` and `implementation-closeout.md`. |
| Local excavator COCO proposals | Exists | Separate perception diagnostic only. | `gpt6_video_annotation/outputs/hf-depth-space-v2/annotation-proposals/coco.json`: 208 images, 3,127 annotations, 70 declared categories. Declared categories are not observed class counts. |
| Local supplemental proposals | Exists | Separate provenance/coverage example. | `gpt6_video_annotation/outputs/hf-depth-space-v2/annotation-supplement/coco.json`: 12 images, 86 annotations. Do not simply sum proposal/supplement counts as accepted masks. |
| Guessed canonical SAM export path | Unavailable at tested path | Locate by manifest if later required; do not invent missing files. | `gpt6_video_annotation/outputs/clip01-full-ontology-v1/runs/sam_from_astra/exports/coco.json`. |
| Tool Hang labels/gold | Not located | New benchmark-specific export/import and review required. | No relevant labels found in this workspace. |
| Excavator action/video synchronization | Unvalidated for this experiment | Defer action-conditioned excavator training. | Closeout records unresolved alignment; no independent validation performed here. |

Only the files in the inventory were hashed. Referenced large masks, source
images, video clocks, and every published bundle asset were not exhaustively
validated in this first part.
