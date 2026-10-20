"""Export inspectable scientific figures for the completed Q preparation gate."""
from pathlib import Path
import json
import re
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.provenance import atomic_json,file_sha256


def main():
    base=ROOT/"experiments/rich_supervision"
    prep=base/"evidence/modal/q-prepare-20261019-v4/q_prepare"
    tests=base/"evidence/modal/q-tests-20261019-v4/q_validation"
    split=json.loads((prep/"split.json").read_text())
    stats=json.loads((prep/"action_statistics.json").read_text())
    manifest=json.loads((prep/"manifest.json").read_text())
    alignment=json.loads((prep/"oracle_alignment.json").read_text())
    smoke=json.loads((tests/"real_data_smoke.json").read_text())
    local_receipt=json.loads((base/"evidence/local/q_pipeline_tests.json").read_text())
    remote_receipt=json.loads((tests/"q_tests_command.json").read_text())
    local_count=int(re.search(r"(\d+) passed",local_receipt["output"]).group(1))
    remote_count=int(re.search(r"(\d+) passed",remote_receipt["output_tail"]).group(1))
    assert manifest["status"]==alignment["status"]==smoke["status"]=="passed"
    assert file_sha256(base/"figures/q_oracle_alignment.png")==manifest["files"]["oracle_alignment.png"]["sha256"]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.top":False,"axes.spines.right":False})
    fig,axes=plt.subplots(1,2,figsize=(12,4.7),layout="constrained")
    names=["train","validation","test"];colors=["#2563eb","#b45309","#cbd5e1"]
    counts=[len(split["partitions"][name]) for name in names]
    axes[0].bar(names,counts,color=colors)
    for i,value in enumerate(counts):axes[0].text(i,value+2,str(value),ha="center")
    axes[0].set(ylim=(0,140),ylabel="Whole episodes",title="Frozen Q split · 200 episodes")
    axes[0].text(.03,.97,"Normalization fitted on training rows only",transform=axes[0].transAxes,va="top",fontsize=10)
    checks=alignment["checks"]
    for name,color in zip(names[:2],colors[:2]):
        indices=[i for i,row in enumerate(checks) if row["partition"]==name]
        axes[1].scatter(indices,[checks[i]["rgb_mae_255"] for i in indices],label=name,color=color,s=24)
    axes[1].axhline(25,color="#475569",linestyle="--",label="Per-image threshold")
    axes[1].set(ylim=(0,30),xlabel="Fixed alignment check",ylabel="Mean absolute RGB error (0–255)",title="Source versus restored simulator images")
    axes[1].legend(frameon=False,fontsize=9)
    fig.suptitle("Q preparation · episode isolation and measured oracle alignment",fontsize=15)
    fig.supxlabel("Oracle geometry is simulator-derived supervision, not human-reviewed gold. Test images and labels remain sealed from the pilot.",fontsize=9)
    figure=base/"figures/q_pipeline.png";fig.savefig(figure,dpi=150);plt.close(fig)
    report=f'''# Q data pipeline and simulator-supervision validation

The controlled pipeline is frozen and verified. No pilot training or held-out test result is claimed by this preparation report.

![Frozen splits and alignment checks](figures/q_pipeline.png)

| Partition | Whole episodes | Oracle tool labels | Uses |
|---|---:|---:|---|
| Training | 120 | 2,400 | Base and auxiliary fitting; action normalization |
| Validation | 30 | 300 | Pilot decisions and checkpoint selection |
| Sealed test | 50 | 0 | Final study only, after a protocol lock |

Action statistics use exactly **{stats['row_count']:,} training rows** and zero validation/test rows.
The split seed is 20261018. Exact duplicate initial RGB, states and trajectories are grouped;
the {len(split['groups'])} observed groups have maximum size {max(map(len,split['groups']))}.
Unrecorded collection lineage remains unknown. Original HDF5 bytes are preserved.

All source frames have a stable four-crop bank: center plus three distinct hash-selected offsets.
Paired arms use the same stateless sample/epoch/frame-slot crop schedule. Validation uses center crops.
Labels join by source dataset, episode, frame, camera and RGB hash; boxes are transformed into the exact crop.
Fully hidden or unknown objects are never converted into absence labels.

## Why the first pilot is B-oracle

The plan permits a separately named simulator-geometry variant. This first A/B-oracle pilot
uses the visible **tool** bounding box from mapped MuJoCo geometries, without a teacher or human-label claim.
Core annotated B and human-reviewed gold remain separate work; their quality gate is not marked passed.
The auxiliary head reads the same final image latent used by the policy and is omitted during inference.

The renderer passed unchanged, predeclared checks on 40 fixed train/validation frames:

- Median full-image RGB error: **{alignment['median_rgb_mae']:.2f}/255**.
- Median RGB error over visible tool pixels: **{alignment['median_object_rgb_mae']:.2f}/255**.
- Repeated state restoration: **pixel-exact** on this pinned runtime.
- Training-only orientation calibration: no vertical flip.

![Source images, oracle boxes and restored simulator images](figures/q_oracle_alignment.png)

The first preparation failed because MuJoCo's default renderer showed robot collision meshes.
Matching robosuite's visual-only geometry groups fixed this without changing thresholds.
A second attempt completed labels but failed optional cleanup. V3 corrected cleanup and passed; V4 also hides diagnostic end-effector sites before freezing the final target cache.
Those earlier attempts are preserved and were not used to train any model.

## Executed checks

The local suite passes **{local_count} tests**; Torch integration is explicitly skipped in the lightweight local environment.
The pinned Modal runtime passes **{remote_count} Q tests**, including the four Torch checks.
Its real-data native-model smoke used rows {smoke['source_rows']}:

| Invariant | Measured result |
|---|---|
| Shared initial model weights | Identical hashes |
| Disabled auxiliary base losses | {smoke['base_losses'][0]:.8f} in both paths |
| Largest disabled-mode base-gradient difference | {smoke['disabled_auxiliary_max_gradient_difference']:.1f} |
| Box-loss gradient norm at final latent projector | {smoke['final_latent_projector_gradient_norm']:.6f} |
| History/future image shape | Two history frames and one future target; 202px crops |
| Cross-partition evaluation | Rejected by the Q allowlist |
| Final test access during pilot | Rejected without a study lock |

The upcoming GPU gate is a discarded one-batch overfit, followed by A and B-oracle seed-7 short fits,
with 20 fixed validation starts each. Shared initialization, sample/crop traces and update counts
must match. The original P checkpoint cannot substitute for Q-A because it was trained on the full episode pool.

## Evidence and persistent artifacts

- [Preparation manifest](evidence/modal/q-prepare-20261019-v4/q_prepare/manifest.json),
  [split](evidence/modal/q-prepare-20261019-v4/q_prepare/split.json),
  [training-only statistics](evidence/modal/q-prepare-20261019-v4/q_prepare/action_statistics.json).
- [Alignment measurements](evidence/modal/q-prepare-20261019-v4/q_prepare/oracle_alignment.json),
  [real-data native-model smoke](evidence/modal/q-tests-20261019-v4/q_validation/real_data_smoke.json),
  [Torch test receipt](evidence/modal/q-tests-20261019-v4/q_validation/q_tests_command.json).
- Split content SHA-256: `{split['sha256']}`.
- Modal Volume: `lewam-rich-supervision-storage`, `/q/q-prepare-20261019-v4/`.
  Labels, crop arrays and original data remain outside Git. Their hashes are in the manifest.
'''
    target=base/"Q_PIPELINE_REPORT.md";target.write_text(report)
    atomic_json(base/"evidence/modal/q-prepare-20261019-v4/report_build.json",{
        "renderer_sha256":file_sha256(Path(__file__)),"manifest_sha256":file_sha256(prep/"manifest.json"),
        "report_sha256":file_sha256(target),"figure_sha256":file_sha256(figure),
        "alignment_preview_sha256":file_sha256(base/"figures/q_oracle_alignment.png")})
    print(target)


if __name__=="__main__":main()
