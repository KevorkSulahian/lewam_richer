"""Rebuild standalone research figures from the preserved diagnostic receipts."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from matplotlib.lines import Line2D
    import numpy as np
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id",default="grounding-check-20261020-v1")
    p.add_argument("--artifacts",type=Path,required=True)
    args=p.parse_args()
    exp=ROOT/"experiments/rich_supervision";ev=exp/"evidence/modal"/args.run_id/"grounding_diagnostics"
    summary=json.loads((ev/"summary.json").read_text())
    assert summary["status"]=="passed" and summary["original_checkpoint_unchanged"]
    assert summary["matched_joint_sample_crop_traces"] and summary["frozen_extraction_source_unchanged"]
    assert not summary["test_evaluated"] and not summary["robot_success_evaluated"]
    assert summary["pretraining_evaluation_overlap"]
    sources=json.loads((ev/"executed_source_hashes.json").read_text())
    frozen_sources=json.loads((ev.parent/"source_manifest.json").read_text())
    for name,digest in sources.items():
        assert digest==frozen_sources[name]==file_sha256(ev.parent/"source"/name)
    files=json.loads((ev/"persistent_artifacts.json").read_text())
    artifact=args.artifacts/"preview_images.npz"
    assert file_sha256(artifact)==files["preview_images.npz"]["sha256"]
    images=np.load(artifact)["images"]
    previews=json.loads((ev/"preview_rows.json").read_text());predictions=json.loads((ev/"box_predictions.json").read_text())
    assert len(images)==len(previews)==16 and all(len(p)==16 for p in predictions.values())
    assert [p["partition"] for p in previews]==["train"]*8+["validation"]*8
    assert len({p["episode_id"] for p in previews[:8]})==len({p["episode_id"] for p in previews[8:]})==8
    fits=summary["frozen_fits"];joint=summary["joint"]
    assert [j["name"] for j in joint]==["ordinary","same_rate","separate_rate"]
    assert len({f["head_initial_sha256"] for f in fits})==1
    colors={1e-5:"#b45309",1e-4:"#7c3aed",1e-3:"#0369a1"}
    names={"ordinary":"Ordinary", "same_rate":"Head LR 1e-5", "separate_rate":"Head LR 1e-3"}
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.top":False,"axes.spines.right":False})
    figures=exp/"figures";figures.mkdir(exist_ok=True)
    generated=[]
    fig,axes=plt.subplots(2,2,figsize=(13,8.5),layout="constrained")
    for fit in fits:
        h=fit["history"];xs=[r["updates"] for r in h];lr=fit["head_lr"]
        axis=axes[0,0] if fit["experiment"]=="eight_frame_memorization" else axes[0,1]
        if fit["experiment"]=="eight_frame_memorization":
            axis.plot(xs,[r["train"]["iou"] for r in h],color=colors[lr],label=f"Head LR {lr:g}",marker=".")
        else:
            axis.plot(xs,[r["validation"]["iou"] for r in h],color=colors[lr],label=f"Validation · LR {lr:g}",marker=".")
            axis.plot(xs,[r["train"]["iou"] for r in h],color=colors[lr],ls="--",alpha=.65)
    axes[0,0].set(title="Can a frozen pretrained image latent support eight boxes?",xlabel="Head-only optimizer updates",ylabel="Training mean box IoU",ylim=(0,1))
    axes[0,1].set(title="Dense labeled probe · frozen original policy",xlabel="Head-only optimizer updates",ylabel="Mean box IoU · solid validation / dashed train",ylim=(0,1))
    histories={j["name"]:json.loads((ev/"joint"/j["name"]/"history.json").read_text()) for j in joint}
    for j,color in zip(joint,["#64748b",colors[1e-5],colors[1e-3]]):
        name=j["name"];h=histories[name]
        assert len(h)==5 and j["updates"]==1280
        assert h[-1]==j["final"]
        axes[1,0].plot([r["epoch"] for r in h],[r["validation"]["act"] for r in h],color=color,label=names[name],marker=".")
        if name!="ordinary":
            axes[1,1].plot([r["epoch"] for r in h],[r["validation"]["iou"] for r in h],color=color,label=names[name],marker=".")
            full=j["full_labeled_validation"]
            axes[1,1].scatter([5],[full["iou"]],color=color,marker="D",s=55,zorder=3)
    initial=joint[0]["initial_validation"]["action_loss"]
    assert all(abs(j["initial_validation"]["action_loss"]-initial)<1e-6 for j in joint)
    axes[1,0].axhline(initial,color="#475569",ls="--",label="Original · zero updates")
    axes[1,0].set(title="Short joint fits · action prediction",xlabel="Epoch · 256 updates each",ylabel="Validation action loss · lower is better",xticks=range(1,6))
    axes[1,1].set(title="Short joint fits · sparse box supervision",xlabel="Epoch · diamonds: all labeled validation rows",ylabel="Mean box IoU · lines: original 32-row subset",ylim=(0,1),xticks=range(1,6))
    for ax in axes.flat:
        ax.legend(frameon=False,fontsize=8.5);ax.grid(alpha=.15)
    fig.suptitle("Where does the extra tool-location lesson break down?",fontsize=17)
    fig.supxlabel("Measured diagnostic learning; one seed, reused pretraining pool. Frozen probes and joint fits have different sampling and schedules. No robot-task success evaluated.",fontsize=9)
    path=figures/"grounding_diagnostic_learning.png";fig.savefig(path,dpi=150);plt.close(fig);generated.append(path)

    fig,axes=plt.subplots(2,2,figsize=(12,7.5),layout="constrained")
    gradient_statistics={}
    for name,lr in (("same_rate",1e-5),("separate_rate",1e-3)):
        trace=json.loads((ev/"joint"/name/"gradient_trace.json").read_text())
        gradient_statistics[name]={}
        for row,group in enumerate(("encoder","projector")):
            valid=[t for t in trace if t[group]["cosine"] is not None]
            xs=[t["updates_completed"] for t in valid]
            ratios=[t[group]["weighted_ratio"] for t in valid]
            cosines=[t[group]["cosine"] for t in valid]
            axes[row,0].plot(xs,ratios,color=colors[lr],marker="o",ms=4,label=names[name])
            axes[row,1].plot(xs,cosines,color=colors[lr],marker="o",ms=4,label=names[name])
            gradient_statistics[name][group]={"nonzero_samples":len(valid),"zero_samples":len(trace)-len(valid),
                "ratio_min":min(ratios),"ratio_median":float(np.median(ratios)),"ratio_max":max(ratios),
                "cosine_min":min(cosines),"cosine_median":float(np.median(cosines)),"cosine_max":max(cosines),
                "negative_cosine_samples":sum(c<0 for c in cosines)}
        for t in trace:
            assert t["measurement"]=="raw_loss_gradients_before_clipping_not_Adam_updates"
    for row,group in enumerate(("encoder","projector")):
        if group=="encoder":axes[row,0].axhline(.1,color="#64748b",ls="--",label="Initial encoder calibration target")
        axes[row,0].set(title=f"{group.capitalize()} · relative gradient magnitude",ylabel="Weighted auxiliary / base gradient norm",yscale="log")
        axes[row,1].axhline(0,color="#64748b",ls="--")
        axes[row,1].set(title=f"{group.capitalize()} · gradient direction",ylabel="Cosine of gradient directions",ylim=(-1,1))
    for ax in axes.flat:
        ax.set_xlabel("Optimizer updates completed before sampled batch");ax.grid(alpha=.15);ax.legend(frameon=False,fontsize=8)
    fig.suptitle("How the box objective interacts with the existing training objective",fontsize=15)
    fig.supxlabel("Raw sampled loss gradients before clipping; not Adam parameter updates or proof of task harm. Zero-norm samples omitted; lines connect diagnostic samples only.",fontsize=9)
    path=figures/"grounding_diagnostic_gradients.png";fig.savefig(path,dpi=150);plt.close(fig);generated.append(path)
    def iou(a,b):
        a=np.array(a);b=np.array(b)
        inter=np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])).prod()
        return float(inter/max(1e-8,np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-inter))
    overlay_statistics={}
    for title,keys,filename,indices in [
        ("Eight training frames · frozen policy; only the new predictor learns",["eight_frame_memorization_lr1e-05","eight_frame_memorization_lr0.001"],"grounding_eight_frame_boxes.png",range(8)),
        ("Validation frames · frozen original policy, dense labeled probe",["frozen_probe_lr1e-05","frozen_probe_lr0.001"],"grounding_frozen_validation_boxes.png",range(8,16)),
        ("Validation frames · fixed final short joint fit",["joint_same_rate","joint_separate_rate"],"grounding_joint_validation_boxes.png",range(8,16))]:
        fig,axes=plt.subplots(2,4,figsize=(13,7.5),layout="constrained")
        overlay_statistics[filename]=[]
        for axis,index in zip(axes.flat,indices):
            record=previews[index];target=record["target"]
            axis.imshow(images[index]);axis.set_axis_off()
            styles=[(target,"#16a34a","-",2.2),(predictions[keys[0]][index],colors[1e-5],"--",1.8),(predictions[keys[1]][index],colors[1e-3],":",2.2)]
            for box,color,style,width in styles:
                x1,y1,x2,y2=np.array(box)*202
                axis.add_patch(Rectangle((x1,y1),x2-x1,y2-y1,fill=False,color=color,ls=style,lw=width))
            values=[iou(predictions[k][index],target) for k in keys]
            axis.set_title(f"{record['episode_id']} · row {record['row']}\nIoU: slow {values[0]:.2f} / fast {values[1]:.2f}",fontsize=9)
            overlay_statistics[filename].append({"row":record["row"],"slow_iou":values[0],"fast_iou":values[1]})
        fig.suptitle(title,fontsize=15)
        fig.legend(handles=[Line2D([0],[0],color="#16a34a",lw=2,label="Correct box · simulator geometry"),
            Line2D([0],[0],color=colors[1e-5],ls="--",lw=2,label="Predicted · head LR 1e-5"),
            Line2D([0],[0],color=colors[1e-3],ls=":",lw=2,label="Predicted · head LR 1e-3")],loc="outside lower center",ncol=3,frameon=False,fontsize=10)
        path=figures/filename;fig.savefig(path,dpi=150);plt.close(fig);generated.append(path)
    gallery=ev.parent/"phase_gallery"
    gallery_summary=json.loads((gallery/"summary.json").read_text())
    assert gallery_summary["status"]=="passed" and gallery_summary["inference_only"] and gallery_summary["new_fits"]==0
    gallery_image=args.artifacts/"phase_images.npz"
    assert file_sha256(gallery_image)==gallery_summary["output_hashes"]["phase_images.npz"]
    gallery_payload=json.loads((gallery/"phase_predictions.json").read_text())
    assert file_sha256(gallery/"phase_predictions.json")==gallery_summary["output_hashes"]["phase_predictions.json"]
    assert file_sha256(gallery/"executed_script.py")==gallery_summary["script_sha256"]
    phase_images=np.load(gallery_image)["images"];phase_records=gallery_payload["records"]
    assert len(phase_images)==len(phase_records)==10 and len({r["episode_id"] for r in phase_records})==2
    for title,keys,filename in [
        ("Across the task sequence · frozen original policy",["frozen_probe_lr1e-05","frozen_probe_lr0.001"],"grounding_phase_frozen_boxes.png"),
        ("Across the task sequence · fixed final short joint fits",["joint_same_rate","joint_separate_rate"],"grounding_phase_joint_boxes.png")]:
        fig,axes=plt.subplots(2,5,figsize=(15,7.1),layout="constrained")
        for axis,index in zip(axes.flat,range(10)):
            record=phase_records[index];axis.imshow(phase_images[index]);axis.set_axis_off()
            for box,color,style in [(record["target"],"#16a34a","-"),
                (gallery_payload["predictions"][keys[0]][index],colors[1e-5],"--"),
                (gallery_payload["predictions"][keys[1]][index],colors[1e-3],":")]:
                x1,y1,x2,y2=np.array(box)*202
                axis.add_patch(Rectangle((x1,y1),x2-x1,y2-y1,fill=False,color=color,ls=style,lw=2))
            values=[iou(gallery_payload["predictions"][k][index],record["target"]) for k in keys]
            axis.set_title(f"{record['episode_id']} · frame {record['frame_index_episode']}\nIoU: slow {values[0]:.2f} / fast {values[1]:.2f}",fontsize=9)
        fig.suptitle(title,fontsize=15)
        fig.legend(handles=[Line2D([0],[0],color="#16a34a",lw=2,label="Correct box"),
            Line2D([0],[0],color=colors[1e-5],ls="--",lw=2,label="Predicted · head LR 1e-5"),
            Line2D([0],[0],color=colors[1e-3],ls=":",lw=2,label="Predicted · head LR 1e-3")],loc="outside lower center",ncol=3,frameon=False)
        path=figures/filename;fig.savefig(path,dpi=150);plt.close(fig);generated.append(path)
    tables=[]
    for fit in fits:
        first,last=fit["history"][0],fit["history"][-1]
        tables.append(f"| {fit['experiment'].replace('_',' ')} | {fit['head_lr']:g} | {last['train']['examples']:,} | {first['train']['loss']:.3f} → {last['train']['loss']:.3f} | {last['train']['iou']:.3f} | {last['validation']['iou']:.3f} |")
    joint_table=[]
    for j in joint:
        full=j["full_labeled_validation"]
        subset=f"{j['final']['validation']['iou']:.3f}" if full else "—"
        joint_table.append(f"| {names[j['name']]} | {j['final']['validation']['act']:.5f} | {subset}"+
            (f" | {full['iou']:.3f} ({full['examples']} labels) |" if full else " | — |"))
    probes={f["head_lr"]:f["history"][-1] for f in fits if f["experiment"]=="frozen_probe"}
    eight={f["head_lr"]:f["history"][-1] for f in fits if f["experiment"]=="eight_frame_memorization"}
    by_name={j["name"]:j for j in joint}
    slow_history=histories["same_rate"];fast_history=histories["separate_rate"]
    for a,b in zip(slow_history,fast_history):
        assert a["valid_training_boxes"]==b["valid_training_boxes"]
        assert a["data_crop_trace_sha256"]==b["data_crop_trace_sha256"]
    labeled_presentations=sum(r["valid_training_boxes"] for r in slow_history)
    presentations=sum(r["train_examples"] for r in slow_history)
    slow_joint=by_name["same_rate"]["full_labeled_validation"]["iou"]
    fast_joint=by_name["separate_rate"]["full_labeled_validation"]["iou"]
    gradient_table=[]
    for name,groups in gradient_statistics.items():
        for group,stats in groups.items():
            gradient_table.append(f"| {names[name]} | {group} | {stats['ratio_min']:.3f}–{stats['ratio_max']:.3f} | {stats['cosine_median']:.3f} | {stats['negative_cosine_samples']}/{stats['nonzero_samples']} |")
    report=f'''# Learning the tool box: diagnostic results

These are measured learning diagnostics from the original trained LeWAM, **not new robot-success results**.
The [earlier task comparison](FINE_TUNING_REPORT.md) remains unchanged: extra supervision did not help in that run.

## What we learned

With the policy completely frozen, validation box IoU at 1,024 head updates was
**{probes[1e-5]['validation']['iou']:.3f} at 1e-5, {probes[1e-4]['validation']['iou']:.3f} at 1e-4,
and {probes[1e-3]['validation']['iou']:.3f} at 1e-3**, on {probes[1e-3]['validation']['examples']} labels.
This demonstrates that useful tool-location information can be decoded from the existing image latent.
In this matched frozen probe, the original low predictor rate was a learning bottleneck.
It does not establish that this explains all of the earlier robot-task result.

In the short joint fits, all-label validation IoU was **{slow_joint:.3f} with the original head rate
and {fast_joint:.3f} with the separate rate**. The corresponding action-validation losses were
**{by_name['same_rate']['final']['validation']['act']:.5f} and {by_name['separate_rate']['final']['validation']['act']:.5f}**;
ordinary continued training was **{by_name['ordinary']['final']['validation']['act']:.5f}**.
These are prediction diagnostics; none of these three new policies has a robot-task success score.

Each supervised joint fit used **{labeled_presentations:,} usable box targets across {presentations:,}
training-example presentations ({labeled_presentations/presentations:.1%})**. The dense frozen probes instead
use a label on every sampled example. This difference is one reason a strong frozen probe does not
guarantee strong joint training under the original sparse sampler.

There is a second weakness to address before a longer run: the coefficient is calibrated only once.
In sampled batches of the separate-rate fit, the weighted auxiliary encoder-gradient norm reached
**{gradient_statistics['separate_rate']['encoder']['ratio_max']:.2f} times the base norm**, despite the initial
0.10 calibration target. The old-rate fit peaked at **{gradient_statistics['same_rate']['encoder']['ratio_max']:.2f}**.
The separate-rate gradients pointed against the combined base objective in
**{gradient_statistics['separate_rate']['encoder']['negative_cosine_samples']}/{gradient_statistics['separate_rate']['encoder']['nonzero_samples']}**
sampled nonzero batches. These are raw gradients before clipping, not proof of actual optimizer displacement or task harm.
The cosines were small ({gradient_statistics['separate_rate']['encoder']['cosine_min']:.3f} to
{gradient_statistics['separate_rate']['encoder']['cosine_max']:.3f}), so the directions were close to perpendicular.
Negative signs alone do not establish a substantial conflict with the task.
Better box learning alone does not establish that this setting produces a better robot policy.

The higher rate is not universally better: on the fixed eight-frame memorization check,
final training IoU was **{eight[1e-5]['train']['iou']:.3f} at 1e-5 and {eight[1e-3]['train']['iou']:.3f} at 1e-3**.
Both runs passed the declared 50% training-loss reduction gate. There is no monotonic-learning-rate claim.

## Frozen pretrained policy: can a new predictor learn the boxes?

Every head starts identically. Only the head learns; encoder parameters and buffers stay fixed.
Small-set runs repeatedly fit the same eight training frames from eight episodes. Dense probes sample
only retained labeled training frames; validation labels never supply gradients. All fixed final heads are shown.

| Diagnostic | Head learning rate | Training frames | Training loss, start → final | Final train box IoU | Final validation box IoU |
|---|---:|---:|---:|---:|---:|
{chr(10).join(tables)}

Each head receives 1,024 updates. IoU is intersection divided by union of predicted and correct boxes;
1 is exact overlap, 0 is no overlap. It is not task accuracy. The eight-frame validation column covers
all retained validation labels and is not a memorization gate. The dense probes use unweighted box
loss, center crops, fixed rates and dense labeled sampling; do not interpret them as direct replicas of sparse joint training.

![Learning curves](figures/grounding_diagnostic_learning.png)

![Eight training frames](figures/grounding_eight_frame_boxes.png)

![Frozen policy: validation box predictions](figures/grounding_frozen_validation_boxes.png)

## Short joint fits: does changing only the head rate help the learning signal?

Three copies load the full original pretrained state with its unchanged action normalization.
All receive 1,280 updates, matching sample/crop schedules, seed 7 and the native five-epoch cosine schedule.
The body starts at 1e-5 in every fit. New heads start fresh, without frozen-probe warmup.
The separate-rate comparison changes the head rate from 1e-5 to 1e-3; both are decayed by the same scheduler.
These are fixed final checkpoints, not checkpoints selected after inspecting outcomes.

| Joint fit | Final validation action loss | Box IoU: existing 32-label subset | Box IoU: all retained validation labels |
|---|---:|---:|---:|
{chr(10).join(joint_table)}

Original zero-update validation action loss: **{initial:.5f}**. Lower is better for that prediction objective;
it does not directly determine robot-task success. The five-epoch schedule differs from the previous twenty-epoch run.

![Joint fit: validation box predictions](figures/grounding_joint_validation_boxes.png)

## Predictions as the tool moves

The original fixed previews mostly show the initial scene. This inference-only supplement shows
the first two validation episodes, five uniformly spaced retained labels per episode. All ten frames
are shown. It changes no fitting or metrics and was declared before supervised joint final outcomes.
The same correct boxes and slow/fast predictor styles apply in both figures.

![Frozen original: phase-spaced predictions](figures/grounding_phase_frozen_boxes.png)

![Joint final: phase-spaced predictions](figures/grounding_phase_joint_boxes.png)

## Is the extra objective pushing against the existing objective?

![Sampled loss gradients](figures/grounding_diagnostic_gradients.png)

| Fit | Parameter group | Observed weighted auxiliary/base norm ratio | Median gradient cosine | Opposing directions / nonzero samples |
|---|---|---:|---:|---:|
{chr(10).join(gradient_table)}

The initial coefficient targets auxiliary encoder gradients at 10% of the base gradient norm.
It is calibrated once; the ratio can change as training progresses. The projector was not separately
calibrated. A negative cosine indicates opposing raw loss-gradient directions on the sampled batch.
These measurements precede gradient clipping and AdamW; they do not measure actual optimizer displacement
and do not establish that a particular gradient caused task failure. Zero-norm observations are excluded from cosine statistics.

## Scope, artifacts and reproducibility

**Proposed next experiment, not executed here:** first teach the new predictor with the existing policy frozen,
then permit limited changes to the policy's image encoder while monitoring and bounding the auxiliary-gradient
contribution. Compare complete robot-task success against both the unchanged source and ordinary continued
training on identical starts before promoting any setting. The present results support that diagnostic direction;
they do not establish that this next experiment will improve task completion.

- One initialization and small bounded diagnostics. Pretraining already saw this demonstration pool.
  No unseen-data generalization or robot-task improvement has been measured here. No test episodes were evaluated.
- Boxes are simulator visible-geometry annotations, not human gold; no relations, contact, 3D pose or teacher labels were added.
- Preview selection is fixed: first retained center-crop label in each of the first eight distinct episodes
  per partition. All sixteen previews are shown; no selection by predicted quality or task success.
- [Declared scope](GROUNDING_DIAGNOSTIC_RUN.md), [complete measurements]({ev.relative_to(exp)}/summary.json),
  [gradient statistics]({ev.relative_to(exp)}/report_validation.json), [executed sources]({ev.parent.relative_to(exp)}/source_manifest.json).
- Original checkpoint SHA-256: `{summary['source_checkpoint_sha256']}`; original weights and extraction buffers verified unchanged.
- Source dataset SHA-256: `{summary['source_dataset_sha256']}`; split `{summary['split_sha256']}`.
- Model/cache/preview binaries stay on Modal Volume `lewam-rich-supervision-storage`,
  `/results/rich_supervision/modal/{args.run_id}/grounding_diagnostics/`; joint checkpoint paths and hashes
  are recorded in each joint receipt. Git contains code, compact receipts and figures only.
- Requested-compute estimate and exclusions: [receipt]({ev.relative_to(exp)}/compute_estimate.json).
  No automatic fit retry, policy deployment or RLM-ledger change.
'''
    dest=exp/"GROUNDING_DIAGNOSTIC_REPORT.md";dest.write_text(report)
    atomic_json(ev/"report_validation.json",{"created_at":utc_now(),"status":"passed",
        "executed_sources_match_preserved_snapshot":True,"matched_head_initialization":True,
        "preview_hash_verified":True,"preview_selection_distinct_episodes":True,
        "phase_gallery_hash_verified":True,"phase_gallery_new_fits":0,
        "gradient_statistics":gradient_statistics,"overlay_statistics":overlay_statistics,
        "eight_frame_loss_drop_gate":{str(f["head_lr"]):f["history"][-1]["train"]["loss"]<.5*f["history"][0]["train"]["loss"] for f in fits if f["experiment"]=="eight_frame_memorization"},
        "renderer_sha256":file_sha256(Path(__file__)),"report_sha256":file_sha256(dest),
        "figure_hashes":{str(p.relative_to(exp)):file_sha256(p) for p in generated},
        "visual_review":"pending separate image inspection"})
    print(json.dumps({"report":str(dest),"figures":[str(p) for p in generated],"gradient_statistics":gradient_statistics},indent=2))


if __name__=="__main__":main()
