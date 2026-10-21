"""Visual report and all three policies' real inference for FT_from_P."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from lewam.rich_supervision.provenance import atomic_json,file_sha256,utc_now
from lewam.rich_supervision.baseline import episode_successes
from lewam.rich_supervision.finetuning import SOURCE_SHA256,PROTOCOL
from scripts.rich.report_inference import probe

GROUPS={(True,True):"Both succeed",(True,False):"Ordinary only",(False,True):"Extra supervision only",(False,False):"Both fail"}
LABELS=["Original trained model","Ordinary fine-tuning","Extra tool supervision"]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id",default="ft-from-P-seed7-20261019-v1")
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--upload",action="store_true")
    parser.add_argument("--final-run-id",default="ft-final-epoch20-20261019-v1")
    args=parser.parse_args();exp=ROOT/"experiments/rich_supervision"
    run=exp/"evidence/modal"/args.run_id;ev=run/"fine_tuning"
    summary=json.loads((ev/"summary.json").read_text())
    assert summary["status"]=="passed" and summary["protocol"]==PROTOCOL
    assert summary["pretraining_evaluation_overlap"] and not summary["generalization_claim"] and not summary["test_evaluated"]
    assert summary["matched_shared_init_and_traces"] and summary["original_checkpoint_unchanged"]
    results=summary["outcomes"];assert [r["arm"] for r in results]==["Original","A","B-oracle"]
    assert results[0]["checkpoint_sha256"]==SOURCE_SHA256
    frozen_path=exp/"evidence/modal/q-prepare-20261019-v4/q_prepare/pilot_validation.json"
    frozen=json.loads(frozen_path.read_text())
    source_videos=[];configs=[];histories=[];initial=[]
    for i,r in enumerate(results):
        stage=ev/r["arm"]
        assert r["evaluation_manifest_sha256"]==file_sha256(frozen_path)
        assert r["episodes"]==20 and r["policy_seed"]==70007 and not r["test_evaluated"]
        flags=episode_successes((stage/"native_results.txt").read_text(),expected_count=20)
        assert flags==r["episode_successes"] and sum(flags)==r["successes"] and r["success_rate"]==sum(flags)/20
        allow=json.loads((stage/"allowlist_receipt.json").read_text())
        assert allow["episode_ids"]==[e["episode_id"] for e in frozen["episodes"]]
        assert allow["pretraining_overlap"] and not allow["fine_tuning_partition_overlap"]
        source_videos.append(json.loads((stage/"video_manifest.json").read_text()))
        if i:
            config=json.loads((stage/"run_config.json").read_text());configs.append(config)
            assert config["initial_checkpoint_sha256"]==SOURCE_SHA256 and config["learning_rate"]==1e-5
            assert config["epochs"]==20 and config["steps_per_epoch"]==256 and len(r["training"]["history"])==20
            assert config["normalization_source"]=="unchanged_P_checkpoint" and config["pretraining_evaluation_overlap"]
            assert r["training"]["optimizer_updates"]==5120 and r["training"]["strict_policy_reload"]=="passed"
            histories.append(r["training"]["history"])
            initial.append(json.loads((stage/"initial_validation.json").read_text()))
    assert configs[0]["initial_shared_state_sha256"]==configs[1]["initial_shared_state_sha256"]==initial[0]["source_state_sha256"]
    cpu=json.loads((exp/"evidence/modal/ft-checks-20261019-v1/fine_tuning_validation/real_data_smoke.json").read_text())
    assert configs[0]["initial_shared_state_sha256"]==cpu["source_state_sha256"]
    assert configs[0]["statistics_sha256"]==configs[1]["statistics_sha256"]
    assert abs(initial[0]["action_loss"]-initial[1]["action_loss"])<1e-6
    for a,b in zip(*histories):
        assert a["data_crop_trace_sha256"]==b["data_crop_trace_sha256"] and a["validation_trace_sha256"]==b["validation_trace_sha256"]
    final_run=exp/"evidence/modal"/args.final_run_id
    final_ev=final_run/"final_epoch_diagnostic"
    final_summary=json.loads((final_ev/"summary.json").read_text())
    assert final_summary["status"]=="passed" and final_summary["training"] is False
    final_results=final_summary["outcomes"]
    assert [r["arm"] for r in final_results]==["A","B-oracle"]
    for r in final_results:
        stage=final_ev/r["arm"]
        flags=episode_successes((stage/"native_results.txt").read_text(),expected_count=20)
        assert flags==r["episode_successes"] and sum(flags)==r["successes"] and r["success_rate"]==sum(flags)/20
        assert r["epochs"]==20 and r["optimizer_updates"]==5120 and r["policy_seed"]==70007
        assert r["evaluation_manifest_sha256"]==file_sha256(frozen_path) and not r["test_evaluated"]
        assert r["checkpoint_sha256"]==json.loads((ev/r["arm"]/"checkpoint_manifest.json").read_text())["lewam_latest.pt"]["sha256"]
        source_videos.append(json.loads((stage/"video_manifest.json").read_text()))
    all_results=results+final_results
    rows=[]
    for i,e in enumerate(frozen["episodes"]):
        flags=[r["episode_successes"][i] for r in results]
        rows.append({"index":i,"episode":e["episode_id"],"budget":e["budget"],"flags":flags,"group":GROUPS[flags[1],flags[2]]})
    counts={g:sum(r["group"]==g for r in rows) for g in GROUPS.values()}
    final_rows=[]
    for i,e in enumerate(frozen["episodes"]):
        flags=[results[0]["episode_successes"][i],*[r["episode_successes"][i] for r in final_results]]
        final_rows.append({"index":i,"episode":e["episode_id"],"budget":e["budget"],"flags":flags,"group":GROUPS[flags[1],flags[2]]})
    final_counts={g:sum(r["group"]==g for r in final_rows) for g in GROUPS.values()}
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    import modal
    volume=modal.Volume.from_name("lewam-rich-supervision-storage")
    def download(item):
        model,index=item;name=f"env_{index}.mp4"
        remote=all_results[model]["video_dir"].removeprefix("/vol/lewam")+"/"+name
        local=out/"videos"/str(model)/name;local.parent.mkdir(parents=True,exist_ok=True)
        if not local.exists():
            temporary=local.with_suffix(".part")
            with temporary.open("wb") as f:
                for chunk in volume.read_file(remote):f.write(chunk)
            temporary.replace(local)
        assert file_sha256(local)==source_videos[model][name]["sha256"]
        metadata=probe(local);stream=metadata["streams"][0]
        assert (stream["width"],stream["height"])==(736,288)
        agent=out/"agent"/str(model)/name;agent.parent.mkdir(parents=True,exist_ok=True)
        if not agent.exists():subprocess.run(["ffmpeg","-v","error","-y","-i",str(local),"-vf","crop=224:224:16:16","-an","-c:v","libx264","-preset","fast","-crf","23","-threads","1","-movflags","+faststart",str(agent)],check=True)
        return f"{model}/{index}",{"remote":remote,"sha256":file_sha256(local),"metadata":metadata,"agent_sha256":file_sha256(agent),"agent_crop_xywh":[16,16,224,224]}
    videos={}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for key,value in pool.map(download,[(m,i) for m in range(5) for i in range(20)]):
            videos[key]=value
            if len(videos)%10==0:print(f"Verified and cropped {len(videos)}/100 fine-tuning inference videos",flush=True)
    payload={"models":[{"label":label,"successes":r["successes"],"selected_epoch":0 if r["training"] is None else min(r["training"]["history"],key=lambda x:x["validation"]["act"])["epoch"]} for label,r in zip(LABELS,results)],"rows":rows,"groups":counts}
    for i,m in enumerate(payload["models"]):m["video_index"]=i
    final_payload={"models":[{"label":label,"successes":r["successes"],"selected_epoch":epoch,"video_index":video}
        for label,r,epoch,video in zip(LABELS,[results[0],*final_results],[0,20,20],[0,3,4])],"rows":final_rows,"groups":final_counts}
    atomic_json(out/"data_final.json",final_payload)
    (out/"data_final.js").write_text("window.FINETUNING_FINAL_DATA="+json.dumps(final_payload)+";\n")
    atomic_json(out/"data.json",payload);(out/"data.js").write_text("window.FINETUNING_DATA="+json.dumps(payload)+";\n")
    shutil.copyfile(Path(__file__).with_name("finetuning_viewer.html"),out/"index.html")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.top":False,"axes.spines.right":False})
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout="constrained")
    for axis,items,title in [(axes[0,0],results,"Primary · action-loss-selected checkpoints"),
                              (axes[0,1],[results[0],*final_results],"Secondary · fixed final epoch 20")]:
        rates=[100*r["success_rate"] for r in items]
        axis.bar(range(3),rates,color=["#64748b","#2563eb","#b45309"],width=.55)
        for i,r in enumerate(items):axis.text(i,rates[i]+2,f"{rates[i]:.0f}% ({r['successes']}/20)",ha="center",fontsize=10)
        axis.set(xticks=range(3),xticklabels=["Original","Ordinary","Extra supervision"],ylim=(0,110),ylabel="Task success (%)",title=title)
    for h,label,color in zip(histories,LABELS[1:],["#2563eb","#b45309"]):
        axes[1,0].plot([r["epoch"] for r in h],[r["validation"]["act"] for r in h],color=color,label=label)
    axes[1,0].axhline(initial[0]["action_loss"],color="#64748b",ls="--",label="Original · zero updates")
    axes[1,0].set(xlabel="Fine-tuning epoch · 256 updates each",ylabel="Validation action loss",title="Validation action loss across fine-tuning")
    axes[1,0].set_xticks([1,5,10,15,20])
    axes[1,0].legend(frameon=False,fontsize=9)
    h=histories[1]
    for partition,style in [("train","--"),("validation","-")]:axes[1,1].plot([r["epoch"] for r in h],[r[partition]["iou"] for r in h],style,color="#b45309",label=partition)
    axes[1,1].set(xlabel="Fine-tuning epoch",ylabel="Mean valid-target box IoU",ylim=(0,1),title="Extra tool-location lesson · box prediction")
    axes[1,1].set_xticks([1,5,10,15,20])
    axes[1,1].legend(frameon=False)
    fig.suptitle("Fine-tuning our trained LeWAM · selected and full-budget checkpoints",fontsize=15)
    fig.supxlabel("Same twenty starts in every evaluation; source saw this demonstration pool during pretraining. Correlated diagnostic results, not a generalization test.",fontsize=9)
    figures=exp/"figures";figure=figures/"finetuning_results.png";fig.savefig(figure,dpi=150);plt.close(fig)
    samples=[next(r for r in final_rows if r["group"]==g) for g in ["Extra supervision only","Ordinary only","Both succeed","Both fail"] if final_counts[g]][:2]
    gifs=[]
    for row in samples:
        dest=figures/f"finetuning_final_start_{row['index']}.gif";parts=[]
        for m,label in enumerate(["Original","Ordinary FT","Extra teaching"]):
            label+=" | "+("success" if row["flags"][m] else "failure")
            parts.append(f"[{m}:v]setpts=PTS/8,fps=4,scale=160:160,pad=160:184:0:24:color=white,drawtext=text='{label}':x=4:y=5:fontsize=11:fontcolor=black[{chr(97+m)}]")
        filters=";".join(parts)+";[a][b][c]hstack=inputs=3:shortest=1,split[x][y];[x]palettegen=max_colors=80[p];[y][p]paletteuse=dither=bayer"
        cmd=["ffmpeg","-v","error","-y"]
        for m in [0,3,4]:cmd += ["-i",str(out/f"agent/{m}/env_{row['index']}.mp4")]
        subprocess.run(cmd+["-filter_complex",filters,str(dest)],check=True);gifs.append(dest)
    delta=results[2]["successes"]-results[1]["successes"]
    finding=(f"Extra tool supervision completed {delta} more tasks than ordinary fine-tuning." if delta>0 else
        f"Extra tool supervision completed {-delta} fewer tasks than ordinary fine-tuning." if delta<0 else
        "The two fine-tuned versions completed the same number of tasks.")
    final_delta=final_results[1]["successes"]-final_results[0]["successes"]
    final_finding=(f"At the fixed final epoch, extra supervision completed {final_delta} more tasks than ordinary fine-tuning." if final_delta>0 else
        f"At the fixed final epoch, extra supervision completed {-final_delta} fewer tasks than ordinary fine-tuning." if final_delta<0 else
        "At the fixed final epoch, the two fine-tuned versions completed the same number of tasks.")
    table=[f"| Original trained model | {results[0]['successes']}/20 ({results[0]['success_rate']:.0%}) | 0 | — | {initial[0]['action_loss']:.5f} |"]
    for label,r,h in zip(LABELS[1:],results[1:],histories):
        best=min(h,key=lambda x:x["validation"]["act"])
        table.append(f"| {label} | {r['successes']}/20 ({r['success_rate']:.0%}) | {256*best['epoch']:,} | {best['epoch']} | {best['validation']['act']:.5f} |")
    for label,r,h in zip(LABELS[1:],final_results,histories):
        table.append(f"| {label} · fixed final epoch | {r['successes']}/20 ({r['success_rate']:.0%}) | 5,120 | 20 | {h[-1]['validation']['act']:.5f} |")
    rel=ev.relative_to(exp);cal=json.loads((ev/"B-oracle/gradient_calibration.json").read_text())
    report=f'''# Fine-tuning the model we already trained

We continued training **two copies of our completed 13-hour LeWAM model**. Both load its full learned weights.
One receives ordinary continued training; the other also learns the tool's location from simulator-derived boxes.
The original trained checkpoint is preserved and evaluated on the same twenty starts.

**Primary, action-loss-selected checkpoints:** {finding}

**Secondary, fixed final epoch:** {final_finding}

This is one fine-tuning seed and twenty paired starts, reused across checkpoint versions. It is not a robust method-level result.

| Model | Completed tasks | Additional updates in evaluated weights | Evaluated epoch | Validation action loss |
|---|---:|---:|---:|---:|
{chr(10).join(table)}

![Actual task outcomes and learning curves](figures/finetuning_results.png)

## What these results mean

The meaningful comparison is **extra supervision versus ordinary fine-tuning**, with equal data and training budget.
The unchanged checkpoint shows whether either version retained or improved the original task performance.
Each fit runs 5,120 updates, but the evaluated checkpoint can come from an earlier epoch selected
by validation action loss. The selected checkpoint has received 256 × its selected epoch additional updates.
The primary difference between the fine-tuned versions is **{5*delta:+d} percentage points** on these twenty starts.
The fixed final-epoch difference is **{5*final_delta:+d} percentage points**. These evaluations are correlated;
there are twenty unique starts, not one hundred independent demonstrations.
The earlier 78% figure averaged three different fifty-episode draws; compare these models using the new
same-start table above. Lower action loss and better box IoU are diagnostic signals, not task success.

The source checkpoint already trained on the released 200-demonstration pool. The twenty starts therefore
are **previously seen during pretraining**. We exclude them from additional fitting, but that does not undo
the original exposure. This experiment measures changes on familiar demonstrations in this simulator runtime;
it does not establish generalization to unseen demonstrations. The separate fifty-episode Q test is not evaluated.

## Why also evaluate the final epoch?

The action-loss rule selected early checkpoints. We added an evaluation-only diagnostic of both
fixed epoch-20 weights so that the full 5,120-update outcome is visible. This addendum was declared
before the supervised task outcomes were available. It adds no training or valid-failure retries.
All five policy versions are reported; the originally declared selected-checkpoint comparison remains
primary. We do not select a winner or revise the checkpoint rule using these task outcomes.

## What changed during fine-tuning

- Both full policies, including their encoders, were updated for 20 epochs × 256 batches = **5,120 optimizer updates**, 64 examples per batch.
- Fresh AdamW at 1e-5, one tenth of the original training learning rate, with matched native base losses, crop schedules and sample order. Pretraining optimizer moments are not resumed.
- The trained checkpoint's architecture and action scaling are preserved. The additional fitting uses the existing 120-episode training group; the fixed 2,048-row validation subset selects a post-update checkpoint from epochs 1–20.
- Source-state hashes and every epoch's sample/crop traces match across both copies. Their zero-update validation action losses match within 1e-6.
- Extra supervision uses a training-only box head on the policy's final image latent. Its initial auxiliary coefficient is {cal['auxiliary_weight']:.6g}, with calibrated encoder-gradient ratio {cal['realized_ratio']:.4f}. No teacher or human-gold annotation is used.
- At the final training epoch, box validation IoU is {histories[1][-1]['validation']['iou']:.3f} on {histories[1][-1]['validation_boxes']} retained labeled rows in the fixed subset. This is not an audit of every cached validation label.
- Both selected checkpoints passed strict native reload. All deployed policies receive only scene observations; no boxes, simulator state or goal image are added to policy inputs.

Native task success is the complete Tool Hang task. All one hundred outcomes, including failures, are preserved.
One training seed and one policy-noise seed do not establish seed robustness. Scoped RNG and matching data hashes
do not establish bitwise GPU replay; any runtime nondeterminism warnings remain in command receipts.

## Watch the real inference

[Open all one hundred recordings](http://127.0.0.1:4175/), with the original model, ordinary fine-tuning and extra
supervision side by side. Switch between selected checkpoints and fixed final-epoch checkpoints, with task-start selection, outcome filters, seeking and playback speed.
The viewer crops to the agent camera; dataset/goal reference panels are not policy inputs.
Recorded video seconds are not model-only inference latency.

Primary paired counts: {', '.join(f'{g}: {n}' for g,n in counts.items())}.
Final-epoch paired counts: {', '.join(f'{g}: {n}' for g,n in final_counts.items())}.
The previews show the fixed final-epoch diagnostic and are chosen deterministically: first start in each nonempty group, ordered extra-only,
ordinary-only, both succeed, both fail, limited to two. All three recordings are shown in that order:
original / ordinary fine-tuning / extra supervision. Playback is **8× the recorded video**, stopping at the shortest recording.

'''
    for row,gif in zip(samples,gifs):report+=f"**Final epoch 20 · {row['group']} · {row['episode']} · start {row['index']+1}**\n\n![Actual inference]({gif.relative_to(exp)})\n\n"
    report+=f'''## Exact evidence and persistent storage

- [Frozen run scope](FINE_TUNING_RUN.md), [complete outcome receipt]({rel}/summary.json), [CPU pretrained-loading/gradient check](evidence/modal/ft-checks-20261019-v1/fine_tuning_validation/real_data_smoke.json).
- [Fixed final-epoch diagnostic](evidence/modal/{args.final_run_id}/final_epoch_diagnostic/summary.json).
- [Original exact-start outcome]({rel}/Original/evaluation_outcome.json), [ordinary fine-tuning]({rel}/A/evaluation_outcome.json), [extra supervision]({rel}/B-oracle/evaluation_outcome.json).
- The run directory preserves source, model-config, checkpoint, action-scaling, sample-trace, native-command and video hashes.
- Source checkpoint SHA-256: `{SOURCE_SHA256}`. Its bytes are unchanged after the run.
- Fine-tuned checkpoint SHA-256: ordinary `{results[1]['checkpoint_sha256']}`; extra supervision `{results[2]['checkpoint_sha256']}`.
- Fixed final-epoch checkpoint SHA-256: ordinary `{final_results[0]['checkpoint_sha256']}`; extra supervision `{final_results[1]['checkpoint_sha256']}`.
- Modal Volume `lewam-rich-supervision-storage`, evidence `/results/rich_supervision/modal/{args.run_id}/fine_tuning/`; checkpoints and native video directories are recorded in each outcome.
- Persistent viewer `/artifacts/fine_tuning_inference/{args.run_id}/`; local `{out}`. Serve with `python -m http.server 4175 --bind 127.0.0.1 --directory {out}`.

Human-gold annotation, teacher supervision, unseen-demonstration evaluation and the final four-arm study remain separate work.
'''
    report_path=exp/"FINE_TUNING_REPORT.md";report_path.write_text(report)
    build={"status":"passed","synthetic":False,"created_at":utc_now(),"run_id":args.run_id,"protocol":PROTOCOL,
        "video_count":100,"final_run_id":args.final_run_id,"videos":videos,"groups":counts,"final_groups":final_counts,"selected_indices":[r["index"] for r in samples],
        "checkpoints":[{"label":label,"sha256":r["checkpoint_sha256"],"persistent_directory":r["checkpoint_dir"]} for label,r in zip([*LABELS,"Ordinary · final epoch","Extra supervision · final epoch"],all_results)],
        "source_outcomes_sha256":file_sha256(ev/"summary.json"),"final_outcomes_sha256":file_sha256(final_ev/"summary.json"),"pretraining_evaluation_overlap":True,"test_evaluated":False,
        "viewer_files":{name:file_sha256(out/name) for name in ("index.html","data.js","data.json","data_final.js","data_final.json")},
        "renderer_sha256":file_sha256(Path(__file__)),"report_sha256":file_sha256(report_path),
        "figures":{p.name:{"sha256":file_sha256(p),"bytes":p.stat().st_size} for p in [figure,*gifs]}}
    atomic_json(run/"fine_tuning_report_build.json",build);atomic_json(out/"manifest.json",build)
    if args.upload:
        destination=f"/artifacts/fine_tuning_inference/{args.run_id}"
        try:
            previous=json.loads(b"".join(volume.read_file(destination+"/manifest.json")));present={e.path for e in volume.iterdir(destination)}
        except FileNotFoundError:previous,present={},set()
        with volume.batch_upload(force=True) as batch:
            for p in out.rglob("*"):
                relative=p.relative_to(out)
                if not p.is_file() or not (p.suffix in {".html",".js",".json"} or relative.parts[0]=="agent"):continue
                remote=f"{destination}/{relative}"
                if relative.parts[0]=="agent":
                    key=f"{relative.parts[1]}/{p.stem.removeprefix('env_')}"
                    if remote.lstrip("/") in present and previous.get("videos",{}).get(key,{}).get("agent_sha256")==file_sha256(p):continue
                batch.put_file(p,remote)
        print(f"Persistent viewer: {destination}")
    print(json.dumps({"report":str(report_path),"successes":[r["successes"] for r in results],"final_successes":[r["successes"] for r in final_results],"extra_minus_ordinary_pp":5*delta,"groups":counts},indent=2))


if __name__=="__main__":main()
