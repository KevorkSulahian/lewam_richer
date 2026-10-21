"""Source-backed research figures and all sixty real staged-policy recordings."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now
from lewam.rich_supervision.finetuning import SOURCE_SHA256
from lewam.rich_supervision.staged import ARMS,WARM_HEAD_SHA256
from lewam.rich_supervision.baseline import episode_successes
from scripts.rich.report_inference import probe

LABELS=["Frozen policy","Ordinary fine-tuning","Staged visual fine-tuning"]
COLORS=["#64748b","#b45309","#0369a1"]
GROUPS={(True,True):"Both succeed",(True,False):"Ordinary only",(False,True):"Staged only",(False,False):"Both fail"}


def paired_counts(reference,candidate):
    counts={"both_succeed":0,"reference_only":0,"candidate_only":0,"both_fail":0}
    for a,b in zip(reference,candidate):counts[{(True,True):"both_succeed",(True,False):"reference_only",(False,True):"candidate_only",(False,False):"both_fail"}[a,b]]+=1
    discordant=counts["reference_only"]+counts["candidate_only"]
    smaller=min(counts["reference_only"],counts["candidate_only"])
    counts["exact_paired_two_sided_p"]=min(1.,2*sum(math.comb(discordant,k) for k in range(smaller+1))/2**discordant) if discordant else 1.
    return counts


def main():
    import modal
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from matplotlib.lines import Line2D
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--run-id",default="staged-dense-seed7-20261020-v1")
    p.add_argument("--output",type=Path,required=True);p.add_argument("--upload",action="store_true")
    args=p.parse_args();exp=ROOT/"experiments/rich_supervision";run=exp/"evidence/modal"/args.run_id;ev=run/"staged_comparison"
    summary=json.loads((ev/"summary.json").read_text())
    assert summary["status"]=="passed" and not summary["test_evaluated"] and summary["native_rollouts"]==60
    training=summary["training"];fits=training["outcomes"];evaluations=summary["evaluations"]
    assert training["source_checkpoint_unchanged"] and training["matched_warm_initialization_and_traces"]
    assert [f["arm"] for f in fits]==list(ARMS)==[e["arm"] for e in evaluations]
    assert fits[0]["final_policy_file_sha256"]==SOURCE_SHA256
    assert [f["policy_updates"] for f in fits]==[0,1280,1024]
    assert len({f["initial_policy_state_sha256"] for f in fits})==len({f["initial_head_state_sha256"] for f in fits})==1
    for name,digest in json.loads((ev/"executed_source_hashes.json").read_text()).items():
        assert file_sha256(run/"source"/name)==digest
    frozen=json.loads((exp/"evidence/modal/q-prepare-20261019-v4/q_prepare/pilot_validation.json").read_text())
    flags=[];video_manifests=[];head_configs=[]
    for fit,result in zip(fits,evaluations):
        stage=ev/fit["arm"]
        measured=episode_successes((stage/"native_results.txt").read_text(),expected_count=20)
        assert measured==result["episode_successes"] and sum(measured)==result["successes"]
        assert result["evaluation_manifest_sha256"]==file_sha256(exp/"evidence/modal/q-prepare-20261019-v4/q_prepare/pilot_validation.json")
        assert result["checkpoint_sha256"]==fit["final_policy_file_sha256"]
        allow=json.loads((stage/"allowlist_receipt.json").read_text())
        assert allow["episode_ids"]==[r["episode_id"] for r in frozen["episodes"]] and not allow["fine_tuning_partition_overlap"]
        assert fit["strict_native_reload"]=="passed" and fit["forbidden_parameter_or_buffer_changes"]==[]
        config=json.loads((stage/"run_config.json").read_text());head_configs.append(config)
        assert config["initial_head_file_sha256"]==WARM_HEAD_SHA256 and config["normalization_source"]=="unchanged_P_checkpoint"
        flags.append(measured);video_manifests.append(json.loads((stage/"video_manifest.json").read_text()))
    assert len({tuple((r["data_crop_trace_sha256"],r["dense_label_trace_sha256"]) for r in fit["history"]) for fit in fits})==1
    assert all(sum(r["labeled_presentations"] for r in fit["history"])==40960 for fit in fits)
    volume=modal.Volume.from_name("lewam-rich-supervision-storage");out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    def retrieve(remote,target,expected):
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():
            temporary=target.with_suffix(target.suffix+".part")
            with temporary.open("wb") as handle:
                for chunk in volume.read_file(remote):handle.write(chunk)
            temporary.replace(target)
        assert file_sha256(target)==expected
        return target
    artifacts=json.loads((ev/"persistent_artifacts.json").read_text())
    remote_root=f"/results/rich_supervision/modal/{args.run_id}/staged_comparison"
    pixels=retrieve(remote_root+"/preview_images.npz",out/"preview_images.npz",artifacts["preview_images.npz"]["sha256"])
    gradient_path=retrieve(fits[2]["full_gradient_trace_path"].removeprefix("/vol/lewam"),out/"all_staged_gradient_updates.jsonl",fits[2]["full_gradient_trace_sha256"])
    trace=[json.loads(line) for line in gradient_path.read_text().splitlines()]
    assert len(trace)==1280 and [r["updates_completed"] for r in trace]==list(range(1280))
    active=[r for r in trace if r["trainable_parameters"]]
    assert len(active)==1024
    for r in active:
        assert r["cap"]==.1 and r["measurement"]=="raw_gradients_before_clipping_not_Adam_displacement"
        for group in ("encoder","projector"):
            a,b=r[group]["base_norm"],r[group]["auxiliary_norm"]
            computed=r["weight"]*b/a if a else 0.
            if not a:assert r["weight"]*b==0.
            assert abs(computed-r[group]["weighted_ratio"])<1e-9 and computed<=.1+1e-6
    max_ratios={g:max(r[g]["weighted_ratio"] for r in active) for g in ("encoder","projector")}
    assert fits[2]["cap_enforced_updates"]==1024
    for group in max_ratios:assert abs(max_ratios[group]-fits[2]["maximum_capped_ratios"][group])<1e-9
    def download(item):
        model,index=item;result=evaluations[model];name=f"env_{index}.mp4"
        remote=result["video_dir"].removeprefix("/vol/lewam")+"/"+name
        native=retrieve(remote,out/"videos"/str(model)/name,video_manifests[model][name]["sha256"])
        metadata=probe(native);stream=metadata["streams"][0]
        assert (stream["width"],stream["height"])==(736,288)
        agent=out/"agent"/str(model)/name;agent.parent.mkdir(parents=True,exist_ok=True)
        if not agent.exists():subprocess.run(["ffmpeg","-v","error","-y","-i",str(native),"-vf","crop=224:224:16:16","-an","-c:v","libx264","-preset","fast","-crf","23","-threads","1","-movflags","+faststart",str(agent)],check=True)
        return f"{model}/{index}",{"native_remote":remote,"native_sha256":file_sha256(native),"agent_sha256":file_sha256(agent),"agent_crop_xywh":[16,16,224,224]}
    videos={}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for key,value in pool.map(download,[(m,i) for m in range(3) for i in range(20)]):
            videos[key]=value
            if len(videos)%10==0:print(f"Verified and cropped {len(videos)}/60 native recordings",flush=True)
    rows=[]
    for i,record in enumerate(frozen["episodes"]):
        outcome=[f[i] for f in flags]
        rows.append({"index":i,"episode":record["episode_id"],"budget":record["budget"],"flags":outcome,"group":GROUPS[outcome[1],outcome[2]]})
    groups={g:sum(r["group"]==g for r in rows) for g in GROUPS.values()}
    payload={"models":[{"label":label,"successes":e["successes"],"video_index":i,"policy_updates":fit["policy_updates"],"head_updates":1280} for i,(label,e,fit) in enumerate(zip(LABELS,evaluations,fits))],"rows":rows,"groups":groups}
    atomic_json(out/"data.json",payload);(out/"data.js").write_text("window.FINETUNING_DATA="+json.dumps(payload)+";\n")
    shutil.copyfile(Path(__file__).with_name("staged_viewer.html"),out/"index.html")
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.top":False,"axes.spines.right":False})
    fig,axes=plt.subplots(2,2,figsize=(12.5,8.3),layout="constrained")
    ax=axes[0,0];rates=[5*e["successes"] for e in evaluations]
    ax.bar(range(3),rates,color=COLORS,width=.55)
    for i,e in enumerate(evaluations):ax.text(i,rates[i]+2,f"{e['successes']}/20 ({rates[i]:.0f}%)",ha="center")
    ax.set(title="Complete robot task · matched starts",ylabel="Task success (%)",ylim=(0,110),xticks=range(3),xticklabels=["Frozen","Ordinary","Staged"])
    for fit,color,label in zip(fits,COLORS,LABELS):
        initial=json.loads((ev/fit["arm"]/"initial_validation.json").read_text());history=fit["history"]
        xs=[0,*[r["epoch"] for r in history]]
        axes[0,1].plot(xs,[initial["box_iou"],*[r["validation"]["box_iou"] for r in history]],color=color,label=label,marker=".")
        axes[1,0].plot(xs,[initial["action_loss"],*[r["validation"]["action_loss"] for r in history]],color=color,label=label,marker=".")
    axes[0,1].set(title="Box prediction · all 299 validation labels",xlabel="Epoch · 256 predictor updates each",ylabel="Mean box IoU",ylim=(0,1),xticks=range(6))
    axes[1,0].set(title="Action prediction · same 2,048 validation rows",xlabel="Epoch",ylabel="Validation action loss · lower is better",xticks=range(6))
    for group,style in (("encoder","-"),("projector","--")):
        axes[1,1].plot([r["updates_completed"] for r in active],[r[group]["weighted_ratio"] for r in active],style,lw=1,color="#0369a1",alpha=.7,label=group)
    axes[1,1].axhline(.1,color="#64748b",ls=":",label="Declared cap")
    axes[1,1].set(title="Staged auxiliary-gradient cap · every active update",xlabel="Predictor updates completed",ylabel="Weighted auxiliary / base gradient norm",ylim=(0,.12))
    for ax in [axes[0,1],axes[1,0],axes[1,1]]:ax.legend(frameon=False,fontsize=8);ax.grid(alpha=.15)
    fig.suptitle("Warm predictor + matched labels + staged visual adaptation",fontsize=16)
    fig.supxlabel("One additional-training seed, twenty familiar starts reused across policies; not unseen-data generalization. Box IoU and task success are separate outcomes.",fontsize=9)
    figures=exp/"figures";figure=figures/"staged_results.png";fig.savefig(figure,dpi=150);plt.close(fig)
    images=np.load(pixels)["images"];previews=json.loads((ev/"preview_rows.json").read_text())
    predictions={arm:json.loads((ev/arm/"box_predictions.json").read_text()) for arm in ARMS}
    assert len(images)==len(previews)==10
    fig,axes=plt.subplots(2,5,figsize=(15,7),layout="constrained")
    for ax,i in zip(axes.flat,range(10)):
        ax.imshow(images[i]);ax.set_axis_off()
        for box,color,style in [(previews[i]["target"],"#16a34a","-"),(predictions["frozen"][i],"#b45309","--"),(predictions["staged"][i],"#0369a1",":")]:
            x1,y1,x2,y2=np.array(box)*202
            ax.add_patch(Rectangle((x1,y1),x2-x1,y2-y1,fill=False,color=color,ls=style,lw=2))
        ax.set_title(f"{previews[i]['episode_id']} · row {previews[i]['row']}",fontsize=9)
    fig.suptitle("Same validation frames · frozen versus staged box prediction",fontsize=15)
    fig.legend(handles=[Line2D([0],[0],color="#16a34a",lw=2,label="Correct box"),Line2D([0],[0],color="#b45309",ls="--",lw=2,label="Frozen predictor"),Line2D([0],[0],color="#0369a1",ls=":",lw=2,label="Staged predictor")],loc="outside lower center",ncol=3,frameon=False)
    boxes_figure=figures/"staged_box_predictions.png";fig.savefig(boxes_figure,dpi=150);plt.close(fig)
    paired={"staged_vs_frozen":paired_counts(flags[0],flags[2]),"staged_vs_ordinary":paired_counts(flags[1],flags[2])}
    samples=rows[:2]  # Fixed before simulator outcomes; never select by success.
    gifs=[]
    for row in samples:
        path=figures/f"staged_inference_start_{row['index']}.gif";cmd=["ffmpeg","-v","error","-y"]
        for model in range(3):cmd += ["-i",str(out/f"agent/{model}/env_{row['index']}.mp4")]
        parts=[]
        for m,label in enumerate(["Frozen","Ordinary","Staged"]):
            label+=" | "+("success" if row["flags"][m] else "failure")
            parts.append(f"[{m}:v]setpts=PTS/8,fps=4,scale=160:160,pad=160:184:0:24:color=white,drawtext=text='{label}':x=4:y=5:fontsize=11:fontcolor=black[{chr(97+m)}]")
        filters=";".join(parts)+";[a][b][c]hstack=inputs=3:shortest=1,split[x][y];[x]palettegen=max_colors=80[p];[y][p]paletteuse=dither=bayer"
        subprocess.run(cmd+["-filter_complex",filters,str(path)],check=True);gifs.append(path)
    table=[]
    for label,fit,result in zip(LABELS,fits,evaluations):
        final=fit["history"][-1]["validation"]
        table.append(f"| {label} | {result['successes']}/20 ({5*result['successes']}%) | {final['box_iou']:.3f} | {final['action_loss']:.5f} | {fit['policy_updates']:,} |")
    delta_frozen=evaluations[2]["successes"]-evaluations[0]["successes"];delta_control=evaluations[2]["successes"]-evaluations[1]["successes"]
    previews_md="\n\n".join(f"**Start {r['index']+1} · {r['episode']} · frozen / ordinary / staged**\n\n![Actual inference]({path.relative_to(exp)})" for r,path in zip(samples,gifs))
    report=f'''# Staged fine-tuning: box prediction and complete robot tasks

All three conditions start from our completed 13-hour policy and the same trained box predictor.
Each predictor gets the same 40,960 labeled-example presentations. This removes the earlier
dense-versus-sparse label mismatch. The frozen policy remains byte-for-byte unchanged.

**Measured task difference:** staged minus frozen **{delta_frozen:+d}/20 tasks ({5*delta_frozen:+d} percentage points)**;
staged minus ordinary **{delta_control:+d}/20 tasks ({5*delta_control:+d} percentage points)**.
These are one-seed engineering results on twenty familiar starts, not a robust method-level conclusion.

**Observed replay limitation:** the unchanged frozen policy scored 13/20 here versus 16/20 in the
earlier same-start reference. A [read-only audit]({ev.relative_to(exp)}/reference_replay_audit.json)
confirmed identical checkpoint bytes, semantically identical model/evaluation configurations,
the same dataset-start manifest and the same nominal flow seed. Three outcome flags changed;
the first recorded agent frame for start 1 was pixel-identical. The cause is unresolved.
This is evidence of run-to-run evaluation variation, so current within-run differences remain provisional.
Neither the earlier nor current valid reference was discarded or repeated to select a favorable baseline.

| Fixed final policy | Complete task success | Box IoU · all 299 validation labels | Action-validation loss | Policy updates |
|---|---:|---:|---:|---:|
{chr(10).join(table)}

All predictors receive 1,280 updates. Box IoU measures localization, not task completion.
The source model already saw the released demonstration pool during its original training.
These starts are excluded from additional fitting, but this is not unseen-data generalization.
The separate fifty-episode test was not unlocked or evaluated.

![Measured outcomes and learning curves](figures/staged_results.png)

## What changed

- Frozen: original policy unchanged; its box predictor continues learning.
- Ordinary: full native action/dynamics/regularization objective updates the policy at initial LR 1e-5.
  Its predictor learns from detached image features and cannot update the policy.
- Staged: epoch 1 policy frozen; epochs 2–3 final image projector; epochs 4–5 projector,
  keypoint convolution and last ResNet block. Initial body LR 1e-6; policy/dynamics layers remain frozen.
- All predictors start from the same learned weights at LR 1e-3. All rates follow the same five-epoch
  cosine schedule. BatchNorm running statistics are frozen in every condition. Action and label sample
  schedules match. Different policy update counts/trainability/rates are deliberate; this is a recipe
  comparison, not an isolated estimate of the benefit of labels alone.
- The staged auxiliary gradient is capped at 10% of the base gradient each active update, over both
  active encoder and final-projector parameters. Independent full-trace readback verified **1,024/1,024**
  active updates; maxima encoder **{max_ratios['encoder']:.6f}**, projector **{max_ratios['projector']:.6f}**.
  Predictor gradients remain unweighted. These are raw gradients before clipping, not Adam parameter
  displacement or a guarantee of unchanged behavior.
- Every frozen buffer and parameter forbidden by the schedule stayed exact. All final policies pass
  strict native reload and retain the source action units. Policy execution uses scene images only;
  the predictor/boxes/simulator state are not inference inputs.

## Watch every actual inference

[Open all sixty recordings](http://127.0.0.1:4176/): frozen, ordinary and staged side by side,
with task-start selection, outcome filters, synchronized playback, seeking and speed selection.
All three use the same twenty initializations, policy seed 70007 and native simulator budgets.
Sixty recordings represent **twenty unique starts**, not sixty independent tasks.

The two animated previews use the first two frozen-manifest starts, regardless of outcome.
Playback is 8× recorded video and
stops at the shortest recording. All failures remain in the complete viewer.

{previews_md}

## The same tool-box frames

![Correct and predicted boxes](figures/staged_box_predictions.png)

Ten fixed frames: first two validation episodes, five uniformly spaced retained labels each.
All three prediction arrays are preserved; the figure compares frozen and staged against correct geometry.
These are simulator visible-geometry boxes, not human gold, teacher labels or contact/alignment supervision.

## Paired task outcomes

| Comparison | Both succeed | Reference only | Staged only | Both fail | Exact paired two-sided p |
|---|---:|---:|---:|---:|---:|
{chr(10).join(f"| {name.replace('_',' ')} | {r['both_succeed']} | {r['reference_only']} | {r['candidate_only']} | {r['both_fail']} | {r['exact_paired_two_sided_p']:.3f} |" for name,r in paired.items())}

The exact paired test conditions on discordant starts. It is exploratory: the starts are a small fixed
validation set, the two comparisons share one candidate, and training seeds were not replicated.
The observed unchanged-reference replay variation is an additional limitation on causal interpretation.
It does not establish unseen-task performance, simulator-version robustness or a general method ranking.
No checkpoint was chosen after inspecting task outcomes; every evaluated policy is fixed final epoch 5.

## Evidence and persistent storage

- [Declared scope](STAGED_FINE_TUNING_RUN.md), [complete measurements]({ev.relative_to(exp)}/summary.json),
  [executed sources]({run.relative_to(exp)}/source_manifest.json), [renderer and video receipts]({run.relative_to(exp)}/staged_report_build.json).
- Original policy SHA-256: `{SOURCE_SHA256}`. Initial predictor SHA-256: `{WARM_HEAD_SHA256}`.
- Final policy hashes: {', '.join(f"{fit['arm']} `{fit['final_policy_file_sha256']}`" for fit in fits)}.
- Modal Volume `lewam-rich-supervision-storage`: results `/results/rich_supervision/modal/{args.run_id}/staged_comparison/`;
  checkpoint and video paths are in each outcome. Full update traces and binary datasets/models remain outside Git.
- Local viewer `{out}`; persistent viewer `/artifacts/staged_inference/{args.run_id}/`.
- [Compute estimate]({ev.relative_to(exp)}/compute_estimate.json) is a requested-resource proxy, not an invoice.
  RLM jobs, files, volumes and budget ledgers remain separate. No valid task failure was retried.

New relation/contact labels, teacher/human-gold supervision, multiple training seeds and the final study remain pending.
'''
    report_path=exp/"STAGED_FINE_TUNING_REPORT.md";report_path.write_text(report)
    build={"status":"passed","created_at":utc_now(),"run_id":args.run_id,"videos":videos,"video_count":60,
        "unique_starts":20,"successes":[e["successes"] for e in evaluations],"paired":paired,
        "gradient_full_trace_sha256":file_sha256(gradient_path),"gradient_guard_updates_verified":1024,"maximum_guard_ratios":max_ratios,
        "selected_preview_indices":[r["index"] for r in samples],"report_sha256":file_sha256(report_path),
        "renderer_sha256":file_sha256(Path(__file__)),"figures":{path.name:{"sha256":file_sha256(path),"bytes":path.stat().st_size} for path in [figure,boxes_figure,*gifs]},
        "viewer_hashes":{name:file_sha256(out/name) for name in ("index.html","data.json","data.js")},"pretraining_evaluation_overlap":True,"test_evaluated":False}
    audit=json.loads((ev/"reference_replay_audit.json").read_text())
    assert audit["current_successes"]==evaluations[0]["successes"] and audit["checkpoint_bytes_equal"]
    build["reference_replay_audit_sha256"]=file_sha256(ev/"reference_replay_audit.json")
    atomic_json(run/"staged_report_build.json",build);atomic_json(out/"manifest.json",build)
    if args.upload:
        destination=f"/artifacts/staged_inference/{args.run_id}"
        with volume.batch_upload(force=True) as batch:
            for path in out.rglob("*"):
                relative=path.relative_to(out)
                if path.is_file() and (path.suffix in {".html",".js",".json"} or relative.parts[0]=="agent"):
                    batch.put_file(path,f"{destination}/{relative}")
    print(json.dumps({"report":str(report_path),"successes":[e["successes"] for e in evaluations],"paired":paired,"verified_gradient_updates":1024},indent=2))


if __name__=="__main__":main()
